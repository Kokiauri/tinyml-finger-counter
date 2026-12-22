# Notes

- Everything goes in data/external/, which is gitignored under data/.
- License: HaGRID is a variant of CC BY-SA 4.0 (the exact terms are in license/en_us.pdf in their GitHub repo). Personal or university use is fine. Credit the dataset in your README/report, and if you ever publish the dataset itself or derived data, ShareAlike applies.
- HaGRID annotations include a user_id. Use it for the split by person from the roadmap.
- None of this replaces your own webcam and board-camera recordings. It's for pretraining (roadmap 2.x and 3.x).

I can download HaGRID and write a script that crops the hands using the boxes, maps them to your 7 classes and saves them to data/hagrid/<class>/. The same crops could feed the 64×64 grayscale preview I mentioned, so you can check that question on real data.

Sources:
- hukenovs/hagrid (GitHub)
- HaGRID paper (WACV 2024)
- cj-mills/hagrid-sample-30k-384p (Hugging Face)
- cj-mills/hagrid-classification-512p-no-gesture-150k (Hugging Face)
- koryakinp/fingers (Kaggle)
- FINNger paper (uses the Fingers dataset)
