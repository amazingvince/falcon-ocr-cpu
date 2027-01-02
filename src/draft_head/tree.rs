//! Best-first EAGLE-2 tree expansion (single-page and global batched rollover)
//! sharing one node-expansion kernel and frontier helpers.
use anyhow::{Result, ensure};

use crate::kernels::Simd;

use super::{
    BatchDraftScratch, DIM, DraftHead, DraftOptions, DraftState, DraftTree, EmbedRow, HEAD_DIM, HEADS, KV_HEADS,
    KV_WIDTH, MAX_TREE, QKV, TREE_TOP_K,
    attend::{attend, top_k_probabilities},
    rms,
};

/// Minimum path probability required to expand global draft nodes beyond the
/// first 8-row SIMD/KV chunk into batch rows 9..=12.
pub(crate) const EXTRA_CHUNK_CONFIDENCE: f32 = 0.72;

#[inline]
fn floor_thresholds(options: DraftOptions) -> (f32, f32) {
    let confidence = options.confidence;
    if confidence >= 1.0 {
        (1.0, 1.0)
    } else if options.path_gate {
        (confidence, confidence)
    } else {
        (confidence * 0.50, confidence * 0.70)
    }
}

#[inline]
fn init_tree_root(tree: &mut DraftTree) {
    tree.len = 1;
    tree.parent[0] = 0;
    tree.depth[0] = 0;
    tree.mask[0] = 1;
}

#[inline]
fn append_tree_node(tree: &mut DraftTree, parent: u8, token: u32, depth: u8) -> usize {
    let u = tree.len;
    tree.tokens[u] = token;
    tree.parent[u] = parent;
    tree.depth[u] = depth;
    tree.mask[u] = tree.mask[parent as usize] | (1_u8 << u);
    tree.len += 1;
    u
}

#[inline]
fn update_backoff(st: &mut DraftState, drafted_any: bool) {
    let backoff = st.options.backoff;
    if !drafted_any {
        st.failures += 1;
        if backoff > 0 {
            st.skip = (1_usize << (st.failures - 1).min(16)).min(backoff);
        }
    } else {
        st.failures = 0;
    }
}

/// Global frontier item `(path_prob, page_idx, parent_node, token, depth)`.
type FrontierItem = (f32, u8, u8, u32, u8);

#[inline]
fn pop_best_frontier(frontier: &mut [FrontierItem], len: &mut usize) -> FrontierItem {
    let mut best = 0;
    for i in 1..*len {
        if frontier[i].0 > frontier[best].0 {
            best = i;
        }
    }
    let item = frontier[best];
    *len -= 1;
    frontier[best] = frontier[*len];
    item
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_children(
    vocab: &[u32],
    logits: &[f32],
    parent_prob: f32,
    node_floor: f32,
    page: u8,
    parent: u8,
    child_depth: u8,
    simd: Simd,
    frontier: &mut [FrontierItem],
    frontier_len: &mut usize,
) {
    let (children, child_n) = top_k_probabilities::<TREE_TOP_K>(logits, simd);
    for &(idx, p) in &children[..child_n] {
        let child_prob = parent_prob * p;
        if child_prob.is_finite() && child_prob >= node_floor && *frontier_len < frontier.len() {
            frontier[*frontier_len] = (child_prob, page, parent, vocab[idx], child_depth);
            *frontier_len += 1;
        }
    }
}

impl DraftHead {
    /// Expands one placed tree node `u` (`parent = tree.parent[u]`, `depth = tree.depth[u]`):
    /// computes QKV at `base + depth`, stores `u`'s KV slot, attends over
    /// verified positions plus `u`'s ancestor chain, runs the block + head, and
    /// records `u`'s hidden state into `tree_hidden[u * DIM..]`.
    #[allow(clippy::too_many_arguments)]
    fn expand_single_node(
        &self,
        st: &mut DraftState,
        tree: &DraftTree,
        tree_hidden: &mut [f32],
        tree_keys: &mut [f32],
        tree_values: &mut [f32],
        u: usize,
        base: usize,
        embed: &impl EmbedRow,
        simd: Simd,
    ) -> Result<()> {
        let k_off = HEADS * HEAD_DIM;
        let parent = tree.parent[u] as usize;
        let depth = tree.depth[u] as usize;
        let token = tree.tokens[u];
        let parent_h = &tree_hidden[parent * DIM..(parent + 1) * DIM];
        self.qkv(st, 1, parent_h, |_| token, embed, base + depth, simd)?;
        let kv_at = u * KV_WIDTH..(u + 1) * KV_WIDTH;
        tree_keys[kv_at.clone()].copy_from_slice(&st.buf.qkv[k_off..k_off + KV_WIDTH]);
        tree_values[kv_at].copy_from_slice(&st.buf.qkv[k_off + KV_WIDTH..k_off + 2 * KV_WIDTH]);

        st.buf.chain_keys.clear();
        st.buf.chain_values.clear();
        let mut m = tree.mask[u] & !1_u8;
        while m != 0 {
            let a = m.trailing_zeros() as usize;
            m &= m - 1;
            let at = a * KV_WIDTH..(a + 1) * KV_WIDTH;
            st.buf.chain_keys.extend_from_slice(&tree_keys[at.clone()]);
            st.buf.chain_values.extend_from_slice(&tree_values[at]);
        }
        attend(st, base + 1, simd);
        self.forward_block_rows(1, |_| parent_h, &mut st.buf, &mut st.scratch, simd)?;
        tree_hidden[u * DIM..(u + 1) * DIM].copy_from_slice(&st.buf.h[..DIM]);
        Ok(())
    }

    /// EAGLE-2 best-first draft tree of up to `max_nodes` drafted tokens and
    /// depth at most `max_depth` after the newest verified position.
    pub(crate) fn draft_tree(
        &self,
        st: &mut DraftState,
        max_nodes: usize,
        max_depth: usize,
        embed: &impl EmbedRow,
        out: &mut DraftTree,
        simd: Simd,
    ) -> Result<()> {
        out.clear();
        let max_nodes = max_nodes.min(MAX_TREE - 1);
        let max_depth = max_depth.min(max_nodes);
        if st.len == 0 || max_nodes == 0 || max_depth == 0 {
            return Ok(());
        }
        if st.skip > 0 {
            st.skip -= 1;
            return Ok(());
        }
        self.draft_tree_inner(st, max_nodes, max_depth, embed, out, simd)?;
        update_backoff(st, out.drafted() > 0);
        Ok(())
    }

    fn draft_tree_inner(
        &self,
        st: &mut DraftState,
        max_nodes: usize,
        max_depth: usize,
        embed: &impl EmbedRow,
        out: &mut DraftTree,
        simd: Simd,
    ) -> Result<()> {
        let base = st.len - 1;
        let confidence = st.options.confidence;
        let (node_floor, expand_floor) = floor_thresholds(st.options);
        let k_off = HEADS * HEAD_DIM;

        let mut tree_hidden = std::mem::take(&mut st.buf.tree_hidden);
        tree_hidden.resize(MAX_TREE * DIM, 0.0);
        let mut tree_keys = std::mem::take(&mut st.buf.tree_keys);
        tree_keys.resize(MAX_TREE * KV_WIDTH, 0.0);
        let mut tree_values = std::mem::take(&mut st.buf.tree_values);
        tree_values.resize(MAX_TREE * KV_WIDTH, 0.0);

        // Root step (node 0): uses the cached query of the newest verified position.
        st.buf.qkv.resize(QKV, 0.0);
        st.buf.qkv[..k_off].copy_from_slice(&st.query);
        st.buf.chain_keys.clear();
        st.buf.chain_values.clear();
        attend(st, base + 1, simd);
        let res = self.forward_block_rows(1, |_| &st.hidden, &mut st.buf, &mut st.scratch, simd);
        if let Err(e) = res {
            st.buf.tree_hidden = tree_hidden;
            st.buf.tree_keys = tree_keys;
            st.buf.tree_values = tree_values;
            return Err(e);
        }
        tree_hidden[..DIM].copy_from_slice(&st.buf.h[..DIM]);

        let mut frontier = [(0.0_f32, 0_u8, 0_u8, 0_u32, 0_u8); MAX_TREE * TREE_TOP_K];
        let mut frontier_len = 0_usize;
        push_children(
            &self.vocab,
            &st.buf.logits,
            1.0,
            node_floor,
            0,
            0,
            1,
            simd,
            &mut frontier,
            &mut frontier_len,
        );
        if frontier_len == 0 {
            st.buf.tree_hidden = tree_hidden;
            st.buf.tree_keys = tree_keys;
            st.buf.tree_values = tree_values;
            return Ok(());
        }

        init_tree_root(out);
        let mut expected_accepted = 0.0_f32;
        let max_len = 1 + max_nodes;
        let mut step_res: Result<()> = Ok(());

        while out.len < max_len && frontier_len > 0 {
            let (path_prob, _, parent, token, depth) = pop_best_frontier(&mut frontier, &mut frontier_len);
            let u = append_tree_node(out, parent, token, depth);
            expected_accepted += path_prob;

            if out.len >= max_len || (depth as usize) >= max_depth || path_prob < expand_floor {
                continue;
            }
            if let Err(e) = self.expand_single_node(
                st,
                out,
                &mut tree_hidden,
                &mut tree_keys,
                &mut tree_values,
                u,
                base,
                embed,
                simd,
            ) {
                step_res = Err(e);
                break;
            }
            push_children(
                &self.vocab,
                &st.buf.logits,
                path_prob,
                node_floor,
                0,
                u as u8,
                depth + 1,
                simd,
                &mut frontier,
                &mut frontier_len,
            );
        }

        st.buf.tree_hidden = tree_hidden;
        st.buf.tree_keys = tree_keys;
        st.buf.tree_values = tree_values;
        step_res?;

        if out.len <= 1 || !expected_accepted.is_finite() || expected_accepted < confidence {
            out.clear();
        }
        Ok(())
    }

    /// Global cross-page best-first EAGLE-2 tree expansion across `states`
    /// (`1..=crate::head_screen::MAX_ROWS` pages), allocating up to `global_budget`
    /// total draft nodes across all pages from a prior [`DraftHead::draft_roots_batch`] call.
    /// `occupied_rows` includes all base rows and any n-gram drafts.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_trees_global_batch<E>(
        &self,
        states: &mut [DraftState],
        work: &mut BatchDraftScratch,
        max_nodes: &[usize],
        max_depth: &[usize],
        occupied_rows: usize,
        global_budget: usize,
        embed: &E,
        trees: &mut [DraftTree],
        simd: Simd,
    ) -> Result<()>
    where
        E: EmbedRow,
    {
        self.draft_trees_global_batch_with_extra(
            states,
            work,
            max_nodes,
            max_depth,
            occupied_rows,
            global_budget,
            EXTRA_CHUNK_CONFIDENCE,
            embed,
            trees,
            simd,
        )
    }

    /// Like [`Self::draft_trees_global_batch`], overriding the path-probability
    /// gate for global rows `9..=12`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_trees_global_batch_with_extra<E>(
        &self,
        states: &mut [DraftState],
        work: &mut BatchDraftScratch,
        max_nodes: &[usize],
        max_depth: &[usize],
        occupied_rows: usize,
        global_budget: usize,
        extra_chunk_confidence: f32,
        embed: &E,
        trees: &mut [DraftTree],
        simd: Simd,
    ) -> Result<()>
    where
        E: EmbedRow,
    {
        let pages = states.len();
        ensure!(
            pages > 0
                && pages <= crate::head_screen::MAX_ROWS
                && trees.len() == pages
                && max_nodes.len() == pages
                && max_depth.len() == pages,
            "global draft batch size mismatch"
        );
        for t in trees.iter_mut() {
            t.clear();
        }
        if global_budget == 0 {
            return Ok(());
        }

        let mut attempted = [false; crate::head_screen::MAX_ROWS];
        let mut budget_starved = [false; crate::head_screen::MAX_ROWS];
        let mut bases = [0_usize; crate::head_screen::MAX_ROWS];
        let mut node_floors = [1.0_f32; crate::head_screen::MAX_ROWS];
        let mut expand_floors = [1.0_f32; crate::head_screen::MAX_ROWS];
        let mut confidences = [1.0_f32; crate::head_screen::MAX_ROWS];
        let mut page_max_len = [1_usize; crate::head_screen::MAX_ROWS];
        let mut page_max_depth = [0_usize; crate::head_screen::MAX_ROWS];
        let mut expected_accepted = [0.0_f32; crate::head_screen::MAX_ROWS];
        let mut tree_hidden: [Vec<f32>; crate::head_screen::MAX_ROWS] = Default::default();
        let mut tree_keys: [Vec<f32>; crate::head_screen::MAX_ROWS] = Default::default();
        let mut tree_values: [Vec<f32>; crate::head_screen::MAX_ROWS] = Default::default();

        let mut frontier = [(0.0_f32, 0_u8, 0_u8, 0_u32, 0_u8); crate::head_screen::MAX_ROWS * MAX_TREE * TREE_TOP_K];
        let mut frontier_len = 0_usize;
        let mut root_top1 = [(0.0_f32, 0_u8, 0_u32); crate::head_screen::MAX_ROWS];
        let mut root_top1_len = 0_usize;
        let mut root_extra = [(0.0_f32, 0_u8, 0_u32); crate::head_screen::MAX_ROWS * TREE_TOP_K];
        let mut root_extra_len = 0_usize;

        for p in 0..pages {
            let st = &mut states[p];
            if st.len == 0 || max_nodes[p] == 0 || max_depth[p] == 0 {
                continue;
            }
            if st.skip > 0 {
                st.skip -= 1;
                continue;
            }
            attempted[p] = true;
            bases[p] = st.len - 1;
            let conf = st.options.confidence;
            confidences[p] = conf;
            let (nf, ef) = floor_thresholds(st.options);
            node_floors[p] = nf;
            expand_floors[p] = ef;
            let cap_nodes = max_nodes[p].min(MAX_TREE - 1);
            page_max_len[p] = 1 + cap_nodes;
            page_max_depth[p] = max_depth[p].min(cap_nodes);

            let (root_h, root_logits) = self.batch_root_outputs(work, p);
            let (top, top_n) = top_k_probabilities::<TREE_TOP_K>(root_logits, simd);
            let mut seeded = false;
            for (rank, &(idx, prob)) in top[..top_n].iter().enumerate() {
                if prob.is_finite() && prob >= nf {
                    if rank == 0 && prob >= conf {
                        root_top1[root_top1_len] = (prob, p as u8, self.vocab[idx]);
                        root_top1_len += 1;
                    } else if root_extra_len < root_extra.len() {
                        root_extra[root_extra_len] = (prob, p as u8, self.vocab[idx]);
                        root_extra_len += 1;
                    }
                    seeded = true;
                }
            }
            if seeded {
                init_tree_root(&mut trees[p]);
                let mut th = std::mem::take(&mut st.buf.tree_hidden);
                th.resize(MAX_TREE * DIM, 0.0);
                th[..DIM].copy_from_slice(root_h);
                tree_hidden[p] = th;
                let mut tk = std::mem::take(&mut st.buf.tree_keys);
                tk.resize(MAX_TREE * KV_WIDTH, 0.0);
                tree_keys[p] = tk;
                let mut tv = std::mem::take(&mut st.buf.tree_values);
                tv.resize(MAX_TREE * KV_WIDTH, 0.0);
                tree_values[p] = tv;
            }
        }

        let admit = |drafted, prob, page: usize| {
            occupied_rows + drafted < 8 || prob >= confidences[page].max(extra_chunk_confidence)
        };

        // Phase A: place depth-1 top-1 roots across pages in descending probability order.
        let k_off = HEADS * HEAD_DIM;
        let mut total_drafted = 0_usize;
        let mut expand_res: Result<()> = Ok(());
        root_top1[..root_top1_len].sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut placed_roots = [(0.0_f32, 0_u8, 0_u32); crate::head_screen::MAX_ROWS];
        let mut placed_roots_len = 0_usize;
        for &(prob, p_u8, token) in &root_top1[..root_top1_len] {
            let p = p_u8 as usize;
            if trees[p].len >= page_max_len[p] || page_max_depth[p] < 1 {
                continue;
            }
            if total_drafted >= global_budget || !admit(total_drafted, prob, p) {
                budget_starved[p] = true;
                continue;
            }
            append_tree_node(&mut trees[p], 0, token, 1);
            total_drafted += 1;
            expected_accepted[p] += prob;
            placed_roots[placed_roots_len] = (prob, p_u8, token);
            placed_roots_len += 1;
        }

        // Phase B: when rollover slots remain, batch-expand placed depth-1 roots
        // and expand secondary branches in global best-first order.
        for &(prob, p_u8, token) in &root_extra[..root_extra_len] {
            if frontier_len < frontier.len() {
                frontier[frontier_len] = (prob, p_u8, 0, token, 1);
                frontier_len += 1;
            }
        }
        if total_drafted < global_budget {
            let mut exp = [(0.0_f32, 0_u8, 0_u32); crate::head_screen::MAX_ROWS];
            let mut exp_len = 0_usize;
            for &(prob, p_u8, token) in &placed_roots[..placed_roots_len] {
                let p = p_u8 as usize;
                if trees[p].len < page_max_len[p] && page_max_depth[p] >= 2 && prob >= expand_floors[p] {
                    exp[exp_len] = (prob, p_u8, token);
                    exp_len += 1;
                }
            }
            if exp_len > 0 {
                expand_res = self.batch_expand_depth1_roots(
                    states,
                    work,
                    &exp[..exp_len],
                    &bases,
                    &node_floors,
                    &mut tree_hidden,
                    &mut tree_keys,
                    &mut tree_values,
                    embed,
                    simd,
                    k_off,
                    &mut frontier,
                    &mut frontier_len,
                );
            }
        } else {
            for &(prob, p_u8, _) in &placed_roots[..placed_roots_len] {
                let p = p_u8 as usize;
                if trees[p].len < page_max_len[p] && page_max_depth[p] >= 2 && prob >= expand_floors[p] {
                    budget_starved[p] = true;
                }
            }
        }

        while expand_res.is_ok() && total_drafted < global_budget && frontier_len > 0 {
            let (path_prob, p_u8, parent, token, depth) = pop_best_frontier(&mut frontier, &mut frontier_len);
            let p = p_u8 as usize;
            if trees[p].len >= page_max_len[p] || (depth as usize) > page_max_depth[p] {
                continue;
            }
            if !admit(total_drafted, path_prob, p) {
                budget_starved[p] = true;
                continue;
            }
            let u = append_tree_node(&mut trees[p], parent, token, depth);
            total_drafted += 1;
            expected_accepted[p] += path_prob;

            if trees[p].len >= page_max_len[p] || (depth as usize) >= page_max_depth[p] || path_prob < expand_floors[p]
            {
                continue;
            }
            if total_drafted >= global_budget {
                budget_starved[p] = true;
                continue;
            }

            let st = &mut states[p];
            if let Err(e) = self.expand_single_node(
                st,
                &trees[p],
                &mut tree_hidden[p],
                &mut tree_keys[p],
                &mut tree_values[p],
                u,
                bases[p],
                embed,
                simd,
            ) {
                expand_res = Err(e);
                break;
            }
            push_children(
                &self.vocab,
                &st.buf.logits,
                path_prob,
                node_floors[p],
                p_u8,
                u as u8,
                depth + 1,
                simd,
                &mut frontier,
                &mut frontier_len,
            );
        }

        if expand_res.is_ok() && total_drafted >= global_budget {
            for &(_, p_u8, _, _, depth) in &frontier[..frontier_len] {
                let p = p_u8 as usize;
                if trees[p].len < page_max_len[p] && (depth as usize) <= page_max_depth[p] {
                    budget_starved[p] = true;
                }
            }
        }

        for p in 0..pages {
            let st = &mut states[p];
            if !tree_hidden[p].is_empty() {
                st.buf.tree_hidden = std::mem::take(&mut tree_hidden[p]);
                st.buf.tree_keys = std::mem::take(&mut tree_keys[p]);
                st.buf.tree_values = std::mem::take(&mut tree_values[p]);
            }
            if trees[p].len <= 1 || !expected_accepted[p].is_finite() || expected_accepted[p] < confidences[p] {
                trees[p].clear();
            }
            let usable = trees[p].drafted() > 0;
            if attempted[p] && (usable || !budget_starved[p]) {
                update_backoff(st, usable);
            }
        }
        expand_res
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_expand_depth1_roots<E>(
        &self,
        states: &mut [DraftState],
        work: &mut BatchDraftScratch,
        exp_slice: &[(f32, u8, u32)],
        bases: &[usize; crate::head_screen::MAX_ROWS],
        node_floors: &[f32; crate::head_screen::MAX_ROWS],
        tree_hidden: &mut [Vec<f32>; crate::head_screen::MAX_ROWS],
        tree_keys: &mut [Vec<f32>; crate::head_screen::MAX_ROWS],
        tree_values: &mut [Vec<f32>; crate::head_screen::MAX_ROWS],
        embed: &E,
        simd: Simd,
        k_off: usize,
        frontier: &mut [FrontierItem],
        frontier_len: &mut usize,
    ) -> Result<()>
    where
        E: EmbedRow,
    {
        let exp_len = exp_slice.len();
        let b = &mut work.buf;
        b.a.resize(exp_len * 2 * DIM, 0.0);
        let mut emb_buf = [0.0_f32; DIM];
        for (r, &(_, p_u8, token)) in exp_slice.iter().enumerate() {
            let p = p_u8 as usize;
            let a_row = &mut b.a[r * 2 * DIM..(r + 1) * 2 * DIM];
            rms(embed.embed_row(token, &mut emb_buf), &mut a_row[..DIM]);
            rms(&tree_hidden[p][..DIM], &mut a_row[DIM..]);
        }
        b.qkv.resize(exp_len * QKV, 0.0);
        self.qkv.linear(&b.a, exp_len, &mut b.qkv, &mut work.scratch, simd)?;

        b.attn.resize(exp_len * k_off, 0.0);
        let mut head_tmp = [0.0_f32; HEAD_DIM];
        for (r, &(_, p_u8, _)) in exp_slice.iter().enumerate() {
            let p = p_u8 as usize;
            let factors = self.rope_factors(bases[p] + 1);
            let row_qkv = &mut b.qkv[r * QKV..(r + 1) * QKV];
            for h_idx in 0..HEADS + KV_HEADS {
                let x = &mut row_qkv[h_idx * HEAD_DIM..(h_idx + 1) * HEAD_DIM];
                rms(x, &mut head_tmp);
                x.copy_from_slice(&head_tmp);
                Self::apply_rope(x, &factors);
            }
            let kv_at = KV_WIDTH..2 * KV_WIDTH;
            tree_keys[p][kv_at.clone()].copy_from_slice(&row_qkv[k_off..k_off + KV_WIDTH]);
            tree_values[p][kv_at].copy_from_slice(&row_qkv[k_off + KV_WIDTH..k_off + 2 * KV_WIDTH]);
            let st = &mut states[p];
            st.buf.qkv.resize(QKV, 0.0);
            st.buf.qkv[..k_off].copy_from_slice(&row_qkv[..k_off]);
            st.buf.chain_keys.clear();
            st.buf.chain_values.clear();
            st.buf
                .chain_keys
                .extend_from_slice(&tree_keys[p][KV_WIDTH..2 * KV_WIDTH]);
            st.buf
                .chain_values
                .extend_from_slice(&tree_values[p][KV_WIDTH..2 * KV_WIDTH]);
            attend(st, bases[p] + 1, simd);
            b.attn[r * k_off..(r + 1) * k_off].copy_from_slice(&st.buf.attn[..k_off]);
        }

        self.forward_block_rows(
            exp_len,
            |r| &tree_hidden[exp_slice[r].1 as usize][..DIM],
            &mut work.buf,
            &mut work.scratch,
            simd,
        )?;

        let v = self.vocab.len();
        for (r, &(prob, p_u8, _)) in exp_slice.iter().enumerate() {
            let p = p_u8 as usize;
            tree_hidden[p][DIM..2 * DIM].copy_from_slice(&work.buf.h[r * DIM..(r + 1) * DIM]);
            push_children(
                &self.vocab,
                &work.buf.logits[r * v..(r + 1) * v],
                prob,
                node_floors[p],
                p_u8,
                1,
                2,
                simd,
                frontier,
                frontier_len,
            );
        }
        Ok(())
    }
}
