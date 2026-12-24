# Notes

- Everything goes in data/external/, which is gitignored under data/.
- License: HaGRID is a variant of CC BY-SA 4.0 (the exact terms are in license/en_us.pdf in their GitHub repo). Personal or university use is fine. Credit the dataset in your README/report, and if you ever publish the dataset itself or derived data, ShareAlike applies.
- HaGRID annotations include a user_id. Use it to split by person (same idea as splitting own recordings by session).
- None of this replaces your own webcam and board-camera recordings. It's only for pretraining and testing the engine. Training data for the demo comes from the board camera.
- Classes: 6, finger count 0–5 (one LED per finger, all off for 0). Plus a 7th, "no hand", once own data exists (empty backdrop images), so the LEDs don't flicker when nobody is there.
- Possible later: crop HaGRID hands with their boxes, map to the 6 classes, save to data/hagrid/<class>/ as 64×64 gray.
- Fingers (Kaggle, koryakinp) is in data/external/fingers-counter/datasets/ as fingers/ (128×128), fingers_32x32/ and fingers_64x64/. The fingers-counter GitHub repo has LFS disabled, so the zip came from Kaggle and the repo's .pkl models are only LFS pointers.

- **cv2 + torch hang (found 2026-12-23):** in the nix shell, if a Python process imports cv2 (before or after torch), torch with more than 1 thread hangs forever on the first conv. Without cv2, 10 threads work (one training step ~0.05 s). Both link the same libgomp, so the root cause is unclear. Workaround: training/export scripts read images with Pillow and never import cv2; OpenCV stays in separate tools (labeling, camera viewer). Fallback if cv2 is ever needed next to torch: `torch.set_num_threads(1)` (~1.5x slower).
- First PyTorch run (Kaggle 64×64, 3× conv+BN+ReLU+pool → GAP → linear, 6142 params, Adam 1e-3, 10 epochs, ~16 s/epoch): test acc 0.999. Test accuracy jumps around between epochs (0.60 at epoch 2, 0.95 at epoch 8), so a single final number is partly luck. Fix later with a validation split and/or a learning-rate schedule.

Sources:
- hukenovs/hagrid (GitHub)
- HaGRID paper (WACV 2024)
- cj-mills/hagrid-sample-30k-384p (Hugging Face)
- cj-mills/hagrid-classification-512p-no-gesture-150k (Hugging Face)
- koryakinp/fingers (Kaggle)
- FINNger paper (uses the Fingers dataset)
