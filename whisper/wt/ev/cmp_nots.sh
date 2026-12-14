for s in en_ls_other en_voxpopuli en_ami en_ls_other2 edge_en; do python3 /work/tools/cmp_ids.py /work/cer_debug/ho_${s}_es.jsonl /work/cer_debug/ho_${s}_en_nots.jsonl; done
python3 /work/tools/cmp_ids.py /work/cer_debug/ev_t_s1_en.jsonl /work/cer_debug/ev_t_n1_en.jsonl
python3 /work/tools/cmp_ids.py /work/cer_debug/ev_t_s1_en.jsonl /work/cer_debug/ev_s_en.jsonl
