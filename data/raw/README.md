# MIT-BIH Arrhythmia Database (raw records)

`mitdb/` holds the 44 MIT-BIH records SimHeart uses: the 22 DS1 and 22 DS2 records of de Chazal et al. (2004). Each record has three files: `.dat` (the two-lead signal at 360 Hz), `.hea` (the header) and `.atr` (the beat annotations). The four paced records (102, 104, 107 and 217) are not used and not included.

`scripts/prepare_data.py` reads these files directly. It downloads a record from PhysioNet only if one of its files is missing.

**Source:** MIT-BIH Arrhythmia Database v1.0.0, <https://physionet.org/content/mitdb/1.0.0/>. The files are unchanged.

**Licence:** Open Data Commons Attribution License v1.0 (<https://physionet.org/content/mitdb/view-license/1.0.0/>).

**Please cite:**

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology* 20(3):45–50 (May–June 2001). doi:10.1109/51.932724
- Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation* 101(23):e215–e220 (2000). doi:10.1161/01.CIR.101.23.e215
