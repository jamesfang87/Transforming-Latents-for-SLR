# Introduction
Thank you for visiting our repository! This is code for my work in the VLM Research Lab, where I worked on isolated sign language recognition. We leverage natural language descriptions of signs and modern data efficient deep learning techniques to improve results.


# Results
| Model | Params | Rec@1 | Rec@5 | Rec@10 | MRR | DCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ST-GCN [1] | 3.1M* | 59.52% | 82.68% | 88.13% | 0.6997 | 0.7637 |
| SignCLIP [2] | 217.0M | 60.0% | 84.0% | 89.0% | N/R | N/R |
| I3D [1] | 15.1M* | 63.10% | 86.09% | 90.86% | 0.7332 | 0.7913 |
| SHuBERT [3] | 86.0M | 65.0% | 87.0% | 91.0% | N/R | N/R |
| OneSign [4] | N/R | 68.41% | 89.24% | N/R | N/R | N/R |
| SignDEG [5] | N/R | 70.4% | 89.0% | 93.0% | N/R | N/R |
| PoET [6] | 0.77M | 73.54% | 92.62% | N/R | N/R | N/R |
| SignSeek [7] | 15.7M | 74.7% | 94.0% | N/R | N/R | N/R |
| PoseFormer [8] | N/R | 75.1% | 93.2% | 95.5% | 0.833 | 0.870 |
| *Ours* | 10.5M | 76.22% | 92.88% | 94.98% | 0.8378 | 0.8735 |
| MoGloss [9] | 205.6M* | 78.0% | 94.0% | N/R | N/R | N/R |
| SignRep [10] | 55.6M* | 81.37% | 96.11% | N/R | 0.8805 | 0.9084 |
| SignEcho [11] | N/R | 82.16% | N/R | N/R | N/R | N/R |

N/R = Not Reported in primary paper.

\* We obtain model parameters by loading released model weights.

![ASL Citizen Parameter-Efficiency Pareto Frontier](./assets/pareto_frontier.svg)

# Quickstart
To train and reproduce our results, you can use the `train.py` script in `src`.
Here are the settings we used (trained on an RTX 2060):
```bash
python src/train.py \
  --data_root data/ASL-Citizen \
  --groups_json data/Minimal-Pairs/splits/groups.json \
  --text_emb_pt data/ASL-Citizen/captions/clip_text_embeddings.pt \
  --epochs 80 \
  --batch_size 8 \
  --grad_accum 4 \
  --num_workers 0 \
  --lr 5e-4 \
  --val_every 1
```

To do evaluation, use the `eval.py` script in `src`.
Here are the settings that we used:
```bash
python src/eval.py \
  --data_root data/ASL-Citizen \
  --checkpoint checkpoints/skateformer_best.pt \
  --eval_split test \
  --groups_json data/Minimal-Pairs/splits/groups.json \
  --batch_size 16 \
  --num_workers 0 \
  --skip_raw_baseline
```
Here, `--skip_raw_baseline` skips the zero-training raw keypoint prototype baseline (mean-pooled XYZ cosine similarity).

# Acknowledgement

We use [SkateFormer](https://github.com/KAIST-VICLab/SkateFormer) as our human pose backbone. We also use [ArcFace](https://github.com/deepinsight/insightface) as a way to increase discrimination between minimal pairs. Many thanks to their authors for their work and open-sourcing their code. 
```bib
@inproceedings{do2024skateformer,
  title={Skateformer: skeletal-temporal transformer for human action recognition},
  author={Do, Jeonghyeok and Kim, Munchurl},
  booktitle={European Conference on Computer Vision},
  pages={401--420},
  year={2024},
  organization={Springer}
}
```

```bib
@inproceedings{deng2019arcface,
  title={Arcface: Additive angular margin loss for deep face recognition},
  author={Deng, Jiankang and Guo, Jia and Xue, Niannan and Zafeiriou, Stefanos},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={4690--4699},
  year={2019}
}
```

# References

[1] A. Desai et al., “ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition,” Advances in Neural Information Processing Systems, vol. 36, pp. 76893--76907, 2023.

[2] Z. Jiang, G. Sant, A. Moryossef, M. Müller, R. Sennrich, and S. Ebling, “Signclip: Connecting Text and Sign Language by Contrastive Learning,” in Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, 2024, pp. 9171--9193.

[3] S. Gueuwou, X. Du, G. Shakhnarovich, K. Livescu, and A. H. Liu, “SHuBERT: Self-Supervised Sign Language Representation Learning via Multi-Stream Cluster Prediction,” in Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2025, pp. 28792--28810.

[4] S. Gan, Y. Yin, X. Liu, D. Tuerdaken, L. Xie, and S. Lu, “OneSign: Unifying Sign Language Understanding Tasks With One Model,” arXiv preprint arXiv:2609.33090, 2026.

[5] J. Hu et al., “DINO Eats Geometry: Self-Supervised Sign Representations That Absorb Articulated Hand Geometry,” arXiv preprint arXiv:2609.06296, 2026.

[6] J. Lascar, J. Françoise, M. Gouiffès, A. Braffort, and D. Fabre, “PoET: Lightweight Pose Encoder Transformer for Online Sign Language Recognition,” in 21st International Conference on Computer Vision Theory and Applications, SCITEPRESS-Science and Technology Publications, 2026, pp. 19--28.

[7] S. Asasi, O. M. Sincan, and R. Bowden, “SignSeek: Learning Transferable Representations for Sign Dictionary Retrieval,” in Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, 2027, pp. 5372--5382.

[8] T. Vandendriessche, M. De Coster, A. Lejon, and J. Dambre, “Representing Signs as Signs: One-Shot Islr to Facilitate Functional Sign Language Technologies,” arXiv preprint arXiv:2502.20171, 2025.

[9] R. Hong and J. Košecká, “MoGloss: Joint Motion and Pseudo-Gloss Pretraining for American Sign Language Understanding,” arXiv preprint arXiv:2611.25333, 2026.

[10] R. Wong, N. C. Camgoz, and R. Bowden, “Signrep: Enhancing Self-Supervised Sign Representations,” in 2025 IEEE/CVF International Conference on Computer Vision (ICCV), IEEE, 2025, pp. 22804--22814.

[11] C. Liu et al., “SignEcho: Asymmetric Unification and Bidirectional Verification for Sign Language Recognition and Generation,” arXiv preprint arXiv:2612.20616, 2026.

