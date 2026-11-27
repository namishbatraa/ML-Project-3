"""v34 feature lists and the query table shared by exp_v34.py and build_v34.py."""
from config import *
import os
from decision import *
from chainfeat import add_chain, CHF

LF34 = ['lnb', 'lnb_rank', 'lnb_rel', 'lnb_img', 'lnb_img_rank', 'lnb_img_rel', 'lnb_img_share', 'lnb_k3', 'lnb_k3_rel',
        'lnb_uimg', 'lnb_uimg_rank', 'lnb_uimg_rel', 'lnb_rimg', 'lnb_rimg_rel', 'is_lnb_exp',
        's4_checked', 's4_inl_max', 's4_clean_max', 's4_n6_clean', 's4_best_bg', 's4_inl_lnbimg',
        's4_clean_rank', 's4_clean_minus_q', 'nbq_lnb'] + [k + x for k in ('sw', 'lda', 'hub', 'krec')
                                                          for x in ('_sim', '_rank', '_gap')]
QF34 = ['q_lnb_max', 'q_lnb_gap', 'q_lnb_img_max', 'q_lnb_img_gap', 'q_lnb_k3_max', 'q_lnb_k3_gap',
        'q_lnb_uimg_max', 'q_lnb_uimg_gap', 'q_lnb_rimg_max', 'q_lnb_rimg_gap', 'q_s4_clean_max', 'q_s4_clean_second'] + [
    'q_' + k + x for k in ('sw', 'lda', 'hub', 'krec') for x in ('_top1', '_gap12')]
HISX = ['his1_lnb_img', 'his1_lnb_uimg', 'his1_lnb_img_rank', 'his1_s4_clean', 'lnb_agree_his1']
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF          # v30's features
QF3 = QF2 + QF34 + HISX; CF3 = CF2 + LF34                                     # v34's features
# v30's tree settings; threads configurable (V3 used 2)
P34 = dict(P_V30, num_threads=int(os.environ.get('V34_THREADS', 0)))


def qfeatures(V, q):
    """per-query features beyond decision.qtable: verified chains (as exp_decision2/build_v30) and, if present, LNBNN"""
    q = q.join(V.groupby('qi')[['lk_n', 'lk_qmax']].first())
    hb = V[V.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi')
    q['his1_lk'] = hb.lk_inl.reindex(q.index); q['lk_max'] = V.groupby('qi').lk_inl.max().reindex(q.index)
    if 'lnb' in V:
        q = q.join(V.groupby('qi')[QF34].first())
        q['his1_lnb_img'] = hb.lnb_img.reindex(q.index); q['his1_lnb_uimg'] = hb.lnb_uimg.reindex(q.index)
        q['his1_lnb_img_rank'] = hb.lnb_img_rank.reindex(q.index); q['his1_s4_clean'] = hb.s4_clean_max.reindex(q.index)
        top = V.sort_values('lnb_img', ascending=False).groupby('qi').head(1).set_index('qi').cand
        q['lnb_agree_his1'] = (top.reindex(q.index) == hb.cand.reindex(q.index)).astype(int)
    return q


def apply_rule(rule, q, V, pn, pc, before):
    """rule: 'v30' = V2's order, known animals re-ordered (hyena v30);
    'layer' = expected-AP layer without new-first moves + re-order (leopard v30); 'layer_nf' = layer with new-first."""
    if rule == 'v30':
        return reorder_known(before, V, pc)
    return reorder_known(decide(q, V, pn, pc, 0.05, new_first=(rule == 'layer_nf')), V, pc)
