BHT on real text messages (Oct 20, 2026)
Data: SMS Spam Collection v.1 (Almeida, Gomez Hidalgo & Yamakami, 2011), UCI Machine Learning Repository,
CC BY 4.0. Copy taken from github.com/justmarkham/pycon-2016-tutorial (data/sms.tsv). Only "ham" used.
Needs: zstd built from github.com/facebook/zstd (make -C lib libzstd) and Brotli from github.com/google/brotli
(cmake -DBUILD_SHARED_LIBS=ON). Put sms.tsv, zstd/ and brotli/ in one data folder, then:
  python3 bht_sms_test.py <BH_MASTER folder> <data folder>
(rename sms_ham_spam.tsv to sms.tsv in the data folder)
