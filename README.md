# Havalimanı e-Gate Sistemleri İçin Mahremiyet Koruyucu Federasyonlu Öğrenme Mimarisi

Bu depo, TÜBİTAK 2209-A / Bitirme Projesi kapsamında geliştirilen iki katmanlı e-Gate simülasyon altyapısını içerir:
- Katman 1 (src/passport_mrz_sim.py): ICAO Doc 9303 uyumlu MRZ ayrıştırma ve Pasif Doğrulama (SOD SHA-256) işlevsel ön kontrol simülasyonu.
- Katman 2 (src/data_partitioning.py & src/fl_skeleton.py): LFW veri seti üzerinde kişi bazında ayrık 10-katlı çapraz doğrulama, Dirichlet (alpha=0.5, 0.1) heterojen kapı dağıtımı ve 10 e-Gate istemci/sunucu iskeleti.

## Kurulum ve Çalıştırma
pip install -r requirements.txt
python src/data_partitioning.py --alpha 0.5 --fold 0
python src/passport_mrz_sim.py
python src/fl_skeleton.py