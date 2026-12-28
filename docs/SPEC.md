# Spesifikasi Produk Master — Super Race

## 1. Identitas & Visi Produk

Super Race adalah simulator balap Formula 1 3D otonom berbasis multi-agent machine learning yang dikemas sebagai aplikasi desktop macOS native (`.app` via `cargo-bundle`, `.dmg` via `hdiutil` atau `create-dmg`). Seluruh keputusan balap—pengemudian 20 mobil, strategi pit, pemilihan sudut kamera siaran, hingga narasi komentator ganda—dijalankan oleh model ML terpisah di atas mesin simulasi Rust deterministik. Pemain berperan sebagai **Tactical F1 Race Director** tanpa menyetir manual saat balapan berlangsung.

### 1.1 Dua Mode Gameplay (Tactical F1 Race Director)

- **Quick Race (1 Balapan):** Memilih `Difficulty` (`Easy`, `Medium`, `Hard`), memilih 1 dari 20 pembalap bawaan (`assets/roster.json`), memilih sirkuit dan jumlah lap (`5`, `7`, `10`, `15`, atau `Full`), memilih cuaca awal (`Rain`, `Normal`, `Hot`, `Cold`) serta toggle `Dynamic Weather (On/Off)`, lalu menyusun strategi pra-balapan (`PreRaceStrategy`: kompon ban start + gaya balapan `Manual` atau `Auto`) sebelum balapan berjalan.
- **Career Mode (Full 1 Grand Prix Season):** Memilih `Difficulty` dan jumlah lap (`5`, `7`, `10`, `15`, atau `Full`) untuk satu musim penuh, memilih 1 dari 20 pembalap lalu mengakses **Edit Karakter** (`PlayerCharacterOverride`: mengubah Arketipe RL, Nama, Negara 3 huruf, Nomor Mobil `1..=99` selain `#17`, dan Kode 3 Huruf), cuaca otomatis mengikuti kalender F1 asli & `ClimateProfile` map dengan `Dynamic Weather` aktif, serta menerapkan format akhir pekan F1 resmi penuh (Practice, Q1/Q2/Q3, Race, Drivers' & Constructors' Championship) dan menu strategi pra-balapan di tiap seri.

### 1.2 Empat Mode Kamera (Kontrak Sprint 3 Bevy)

Saat balapan berjalan, pemain dapat berpindah sudut pandang secara langsung:
1. `Broadcast / Cinematic`: kamera siaran otomatis oleh AI TV Director.
2. `3rd Person Wide POV`: kamera eksternal jarak jauh mengikuti mobil karakter pemain.
3. `3rd Person Mid POV`: kamera eksternal jarak menengah mengikuti mobil karakter pemain.
4. `1st Person POV`: kamera kokpit/helm mengikuti mobil karakter pemain.

Arah visual mengadopsi estetika PBR gaya Trackmania: permukaan aspal bersih dengan variasi kekasaran mikro yang tajam, kerb berkontras tinggi, pencahayaan matahari terarah yang tegas, bayangan kontak kuat, serta keterbacaan siluet mobil pada kecepatan tinggi di atas 300 km/jam. Aplikasi menargetkan performa stabil 60 FPS pada perangkat keras Apple Silicon dengan beban inferensi ML seluruh grid di bawah 1 ms per frame.

## 2. Grid & Regulasi F1 Resmi (20 Mobil / 10 Tim)

### 2.1 Struktur Grid & Klasemen

Kompetisi diikuti 20 mobil yang terbagi menjadi 10 tim resmi konstruktor F1 dari *single source of truth* `assets/roster.json`, masing-masing menurunkan 2 pembalap. Pembedaan visual antar rekan setim menggunakan nomor mobil unik (`1..=99`, nomor `#17` dipensiunkan) dan warna kamera T-Cam: **Hitam (`#111111`)** untuk Car #1 (`TCamColor::Primary`) dan **Kuning Stabilo (`#E8FF00`)** untuk Car #2 (`TCamColor::Secondary`). Resolusi bentrok nomor saat pemain mengubah karakter di Career Mode dilakukan secara deterministik dengan memprioritaskan nomor pemain lalu mengalihkan NPC yang bentrok ke nomor bebas terkecil pada pool `2..=99` (mengecualikan `#17`). Seluruh pembalap bersaing pada *Drivers' Championship* (20 pembalap), sementara *Constructors' Championship* (10 tim) dihitung dari akumulasi poin kedua mobil dalam tiap tim.

| Team ID | Kode | Nama Tim | Negara | Primary / Secondary / Accent | Pembalap Car #1 (`car_id`, `#`, Kode, Arketipe) | Pembalap Car #2 (`car_id`, `#`, Kode, Arketipe) |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `VAL` | Scuderia Valenti | `ITA` | `#D91E2A` / `#141416` / `#D4AF37` | `0`, `#12` `MOR` (`ApexQualifier`) | `1`, `#48` `BEL` (`SmoothAllRounder`) |
| `1` | `NOR` | Nordstern Racing | `GER` | `#BFC5CC` / `#121518` / `#00D2BE` | `2`, `#7` `WEB` (`TyreWhisperer`) | `3`, `#64` `VAN` (`ApexQualifier`) |
| `2` | `APX` | Apex Dynamics GP | `AUT` | `#0B1B3D` / `#1A2233` / `#F5C400` | `4`, `#1` `VDJ` (`RainMaster`) | `5`, `#25` `SAL` (`IronDefender`) |
| `3` | `WST` | Westbrook Motorsport | `GBR` | `#FF6B00` / `#1E1F22` / `#F4F6F8` | `6`, `#5` `BRK` (`LateBraker`) | `7`, `#79` `MER` (`SmoothAllRounder`) |
| `4` | `KUR` | Kurogane Works F1 | `JPN` | `#F5F5F0` / `#2B2E34` / `#E1251B` | `8`, `#21` `TAK` (`LateBraker`) | `9`, `#86` `PRA` (`RainMaster`) |
| `5` | `VEL` | Veloce-Aurelia Racing | `FRA` | `#0057E7` / `#1B2028` / `#FF3B8D` | `10`, `#9` `LAU` (`IronDefender`) | `11`, `#37` `MAR` (`LateBraker`) |
| `6` | `HLV` | Helvetia Motorsport | `SUI` | `#39FF14` / `#101214` / `#E2E6EA` | `12`, `#28` `KEL` (`TyreWhisperer`) | `13`, `#42` `MEN` (`ApexQualifier`) |
| `7` | `CAL` | Caledonia Grand Prix | `GBR` | `#00594C` / `#181C1B` / `#C8A96B` | `14`, `#15` `NAV` (`IronDefender`) | `15`, `#52` `TRE` (`SmoothAllRounder`) |
| `8` | `PAC` | Pacifico Corsa | `USA` | `#2B6CB0` / `#1C2536` / `#FF5A36` | `16`, `#19` `CAR` (`LateBraker`) | `17`, `#33` `CHA` (`TyreWhisperer`) |
| `9` | `BOR` | Boreal Motorsport | `FIN` | `#00A8E8` / `#162044` / `#F0F4F8` | `18`, `#71` `KOR` (`RainMaster`) | `19`, `#94` `LIN` (`IronDefender`) |

### 2.2 Sistem Poin Top 10 Resmi

Setiap akhir balapan jarak penuh, 10 finis teratas memperoleh poin resmi berikut:

| Posisi Finis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11–20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Poin | `25` | `18` | `15` | `12` | `10` | `8` | `6` | `4` | `2` | `1` | `0` |

### 2.3 Format Akhir Pekan Balapan

1. **Practice (Opsional / Fast-Forward)**: Sesi latihan bebas dengan opsi percepatan waktu simulasi untuk pengumpulan baseline grip, suhu trek, dan kalibrasi strategi ban oleh Race Engineer AI.
2. **Qualifying (3 Tahap Eliminasi Resmi F1)**:
   - **Q1**: 20 mobil bersaing; 5 catatan waktu terlambat tereliminasi pada posisi grid 16–20, 15 mobil lolos ke Q2.
   - **Q2**: 15 mobil bersaing; 5 catatan waktu terlambat tereliminasi pada posisi grid 11–15, 10 mobil lolos ke Q3.
   - **Q3**: 10 mobil memperebutkan Pole Position (posisi grid 1–10). Menyediakan mode simultan serta opsi **1-by-1 shootout** (*broadcast*) agar TV Director dan Komentator dapat menyorot satu putaran penuh per mobil.
3. **Race (Standing Start)**: 20 mobil berbaris sesuai hasil kualifikasi pada 10 baris *staggered* (2 kolom), mengikuti sekuens 5 lampu start (`LIGHT_Start_01` sampai `LIGHT_Start_05`), dan dilepas pada momen lights out.

### 2.4 Regulasi Ban & DRS

- **Kewajiban Dua Kompon Kering**: Pada balapan kering, setiap mobil wajib menggunakan minimal 2 kompon kering berbeda (`Soft`, `Medium`, atau `Hard`). Kewajiban ini gugur secara otomatis apabila Race Control menyatakan lintasan basah (`wet_race_declared == true`) atau mobil memasang ban `Intermediate` maupun `FullWet`.
- **Regulasi DRS**:
  - Aktif mulai lap 3 (atau 2 lap setelah restart dari Safety Car/Red Flag).
  - Tersedia jika jarak waktu mobil terhadap mobil di depannya `< 1.0 detik` tepat saat melintasi `DRS Detection Point`.
  - Otomatis dinonaktifkan apabila kondisi trek dinyatakan basah, terdapat bendera kuning lokal di zona DRS, atau status lintasan `VSC`, `SafetyCar`, maupun `RedFlag`.

### 2.5 Regulasi Race Control

| Event / Status | Aturan Teknis & Penalti |
| --- | --- |
| **Track Limits** | Keluar batas lintasan (4 roda di luar garis putih) dicatat sebagai pelanggaran. Pelanggaran ke-1 dan ke-2: peringatan telemetri. Pelanggaran ke-3: bendera hitam-putih. Pelanggaran ke-4 dan setiap kelipatan berikutnya: penalti waktu `+5.0 detik`. |
| **Local Yellow** | Diterapkan per sektor (`1..=3`) saat ada mobil melambat/berhenti atau puing besar. Menyalip dilarang di sektor terdampak dan DRS sektor dinonaktifkan. |
| **Virtual Safety Car (VSC)** | Seluruh mobil wajib mempertahankan kecepatan di bawah batas delta referensi per mini-sektor. Jendela pit tetap terbuka; menyalip dilarang kecuali melewati mobil rusak/lambat. |
| **Safety Car (SC)** | Safety Car fisik keluar dari pit lane, memandu barisan 20 mobil dengan kecepatan terkendali hingga lintasan aman, lalu masuk kembali ke pit pada akhir lap pemanggilan restart. |
| **Red Flag** | Balapan dihentikan saat insiden berat atau hujan ekstrem. Semua mobil wajib kembali ke pit lane, tim diizinkan mengganti ban dan memperbaiki sayap rusak secara bebas. Restart dilakukan melalui standing start atau rolling start sesuai keputusan Race Control. |
| **Blue Flag** | Aktif untuk *backmarker* yang sedang didekati mobil lebih cepat pada lap lebih depan dalam rentang waktu `<= 1.2 detik`. *Backmarker* wajib memberi jalur aman agar pemimpin balapan dapat menyalip tanpa hambatan berarti. |
| **Pit Lane & Double-Stack** | Tersedia 10 garasi / `PitBox` (1 per tim, terindeks `team_id` `0..10`). Mendukung skenario *double-stack pit stop* dengan pelacakan okupansi kotak pit (`occupied_by_car_id`) dan penanda kesiapan antrean rekan setim (`is_teammate_in_pit`). |

### 2.6 Skala Poin Jarak Terpotong (Red Flag Tanpa Restart)

Apabila balapan dihentikan permanen sebelum jarak penuh tercapai, poin diberikan berdasarkan persentase jarak tempuh pemimpin balapan sesuai regulasi resmi F1 (minimal 2 lap tanpa SC/VSC agar memenuhi syarat):

| Persentase Jarak Tempuh | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `< 25%` | `6` | `4` | `3` | `2` | `1` | `0` | `0` | `0` | `0` | `0` |
| `25%` s.d. `< 50%` | `13` | `10` | `8` | `6` | `5` | `4` | `3` | `2` | `1` | `0` |
| `50%` s.d. `< 75%` | `19` | `14` | `12` | `9` | `8` | `6` | `5` | `3` | `2` | `1` |
| `>= 75%` | `25` | `18` | `15` | `12` | `10` | `8` | `6` | `4` | `2` | `1` |

## 3. Cuaca Dinamis & 5 Kompon Ban

### 3.1 Status Cuaca Real-Time

Simulasi memodelkan evolusi cuaca kontinu berbasis `ClimateProfile` kalender F1 sirkuit dengan field kontrak `weather_state` / `weather_condition` (empat status diskret), `ambient_temp_c`, `track_temp_c`, `track_wetness` (`0.0..=1.0`), `rain_intensity` (`0.0..=1.0`), `drying_line_factor` (`0.0..=1.0`), prakiraan radar probabilistik `WeatherRadar` 5 lap ke depan (`lap_offset: 1..=5`, `predicted_condition`, `rain_probability`, `confidence`), serta `forecast_wetness`:

- `Clear`: langit cerah, radiasi matahari penuh, suhu aspal naik cepat, laju pengeringan tinggi.
- `Overcast`: berawan, suhu aspal moderat, degradasi termal menurun tipis.
- `LightRain`: hujan ringan, `track_wetness` naik bertahap menuju `0.35–0.65`, mulai terbentuk semprotan air (*spray*) ringan di belakang ban.
- `HeavyRain`: hujan deras, `track_wetness` mendekati `0.75–1.00`, spray tebal mengurangi jarak pandang visual, dan risiko *aquaplaning* meningkat tajam pada ban slick maupun kecepatan tinggi di atas genangan.

Saat hujan mereda, simulasi menghitung pembentukan **drying line** (`drying_line_factor`) di sepanjang racing line berdasarkan frekuensi lintasan mobil per segmen jarak `s`. Area `RubberedLine` mengering lebih cepat daripada `CleanAsphalt` di sisi luar, menciptakan dinamika risiko ketika pembalap keluar dari jalur ideal saat menyalip.

### 3.2 Karakteristik 5 Kompon Ban

Tabel di bawah mendefinisikan parameter relatif yang dikonsumsi `sim-core`:

| Kompon | Kategori | Peak Grip Relatif | Laju Degradasi | Titik Tyre Cliff (Sisa Umur) | Jendela Suhu Optimal | Toleransi Air (`track_wetness`) |
| --- | --- | --- | --- | --- | --- | --- |
| `Soft` | Kering | `1.00` | Tinggi (`1.45x`) | `30%` | `90–115 °C` | `0.00–0.12` |
| `Medium` | Kering | `0.94` | Sedang (`1.00x`) | `25%` | `95–120 °C` | `0.00–0.15` |
| `Hard` | Kering | `0.88` | Rendah (`0.68x`) | `20%` | `100–130 °C` | `0.00–0.18` |
| `Intermediate` | Basah Ringan | `0.86` (optimal di air sedang) | Sedang-Tinggi di aspal kering (`1.60x`) | `28%` | `65–95 °C` | `0.15–0.65` |
| `FullWet` | Basah Lebat | `0.80` (optimal di air tinggi) | Sangat Tinggi di aspal kering (`2.20x`) | `32%` | `50–80 °C` | `0.50–1.00` |

## 4. Ekosistem Multi-Agent ML

1. **20 Pembalap F1 (Deep RL PPO/SAC — Policy Sharing)**
   - Pelatihan dilakukan di Python via `py-bridge` dengan Gymnasium wrapper di atas `sim-core` yang identik secara fisika.
   - Seluruh observasi diekstrak ke dalam struct terpisah `CarObservation` (`OBS_DIM = 31`) yang bersifat **relatif penuh terhadap kendaraan sendiri** (11 raycast, `lookahead_curvature`, `lateral_offset`, `heading_error_rad`, kecepatan lokal, `slip_angle_rad`, kondisi ban, `track_wetness`, DRS, `track_temp_norm`, `ambient_temp_norm`, dan `effective_style_vec` 5D). Koordinat absolut dunia `(x, y)` maupun `world_pos_xyz` dan `world_yaw_rad` dari `TelemetryFrame` dilarang masuk ke `CarObservation` agar kebijakan bersifat generalizable lintas sirkuit.
   - **Strategi Policy Sharing (Sprint 2):** Untuk melatih 20 pembalap secara efisien tanpa melatih 20 jaringan saraf terpisah dari nol, pelatihan PPO/SAC menerapkan *policy sharing* berbasis **6 arketipe kepribadian** (`ApexQualifier`, `LateBraker`, `TyreWhisperer`, `RainMaster`, `IronDefender`, `SmoothAllRounder`) dengan *conditioning vector* 5D `effective_style_vec = [aggression, tyre_care, wet_skill, late_brake, defence]`, dipadukan dengan domain randomization suhu/cuaca penuh dan penyesuaian *Tactical Directive* (`Conservative`/`Balanced`/`Aggressive`, `Attacking`/`Defensive`, atau `Auto`).
   - Pada aplikasi produksi, kebijakan diekspor ke bobot ringan dan dijalankan melalui inferensi forward-pass Rust murni di dalam `sim-core` dengan target latensi total `< 1 ms/frame` untuk seluruh 20 mobil.

2. **Race Engineer AI**
   - Mengonsumsi telemetri kondisi ban, bahan bakar, interval posisi di pit window, serta prakiraan probabilistik cuaca 3–5 lap ke depan (`forecast_wetness`).
   - Menghasilkan rekomendasi waktu pit stop, pilihan kompon, strategi *undercut* atau *overcut*, serta penyesuaian risiko saat transisi hujan atau jendela VSC/SC.

3. **AI TV Director**
   - Dilatih secara offline dari replay telemetri balapan untuk memilih sudut kamera optimal (trackside tele, helicopter, onboard T-cam, chase cam, pit lane cam) dan subjek mobil fokus.
   - Fungsi reward menggabungkan **predictive lookahead reward 3–5 detik** (memberi skor tinggi ketika kamera sudah mengarah ke duel overtake, kesalahan pengereman, atau insiden tepat sebelum terjadi) dan **penalti anti-jitter** untuk mencegah perpindahan kamera terlalu cepat dan menjaga durasi shot minimum yang nyaman ditonton.

4. **Duo Komentator AI**
   - Dua persona komentator (Play-by-Play dan Color Analyst) berbasis fine-tuned SLM 0.5B–1.5B dengan LoRA yang menerima ringkasan peristiwa terstruktur dari `TelemetryFrame` (termasuk `weather_condition`, `flags`, `lap`, `sector`, `track_limits_warnings`, `penalty_sec`, `dnf`, dan `in_pit`).
   - **Hype & Interruption Classifier** memantau lonjakan kecepatan duel, gap overtake, insiden, dan lampu merah start untuk memicu interupsi natural dari Play-by-Play saat terjadi momen kritis.
   - Sintesis suara memakai **Piper atau Kokoro ONNX TTS** yang dieksekusi asinkron pada background thread dan diputar melalui audio worker thread terpisah tanpa pernah menahan loop fisika 60 Hz maupun frame Bevy.

5. **Batas Jalur Klasik (Non-ML)**
   - Logika spline/waypoint follower klasik dibatasi secara ketat hanya untuk pengemudian **Safety Car fisik**, navigasi **masuk dan keluar kotak pit**, serta skrip test harness deterministik di dalam `tests/`.

## 5. Visual 3D Trackmania, Sirkuit & 8 Kategori Aset

### 5.1 Daftar Sirkuit & Pipeline GIS/OSM 4 Lapis

Monza menjadi sirkuit pembuka (Sprint 1–3) karena variasi lintasan lurus kecepatan tinggi, zona pengereman berat, dan chicane teknis. Ekspansi Sprint 6 menambahkan Red Bull Ring dan Suzuka melalui pipeline Blender CLI otomatis 4 lapis:

1. **Lapis 1 (DEM Elevasi)**: Mesh medan dan kontur vertikal lintasan dibangkitkan dari data elevasi digital nyata.
2. **Lapis 2 (OSM Bangunan & Jalan)**: Bangunan pendukung, paddock, tribun utama, serta jalur akses diambil dari vektor OpenStreetMap.
3. **Lapis 3 (Hero Landmarks)**: 3–5 bangunan ikonik per sirkuit (contoh di Monza: main grandstand, pit building dengan podium atas, control tower, serta struktur jembatan/gantry ikonik) dibuat secara parametrik.
4. **Lapis 4 (GPU Instancing & LOD)**: Pohon, tiang lampu, pagar penahan, dan kerumunan penonton disebar melalui instancing dan tingkat detail bertahap agar konsumsi GPU tetap terkendali pada macOS.

### 5.2 Delapan Kategori Aset Wajib

| # | Kategori Aset | Deskripsi Teknis |
| --- | --- | --- |
| 1 | Map & Environment | Medan luar lintasan, lanskap pepohonan instanced, backdrop cakrawala, pencahayaan langit PBR. |
| 2 | Lintasan + Physics Surface Zones | Mesh lintasan dengan pemetaan zona fisika: `CleanAsphalt`, `RubberedLine`, `WetLine`, `Kerb`, `Grass`, `GravelTrap`. |
| 3 | Mobil F1 Modular Breakable | Rigid-body modular (bukan ragdoll manusia) dengan sayap lepas, flap DRS bergerak, roda terpisah, **10 tekstur livery tim** (lebih hemat VRAM dibanding livery individu per mobil) yang dipadukan dengan variasi `car_number` dan warna kamera T-Cam (**Hitam** / **Kuning Stabilo**). Budget poligon LOD0 dibatasi ketat pada **20.000–30.000 tris per mobil** untuk menjaga kestabilan 60 FPS saat 20 mobil tampil bersamaan di layar. |
| 4 | Driver Hybrid Rig | Di kokpit memakai IK setir + spring-damper leher/helm terhadap gaya G; saat selebrasi podium beralih ke full humanoid rig. |
| 5 | Podium | Struktur podium 3 tingkat di atas pit building lengkap dengan latar sponsor dan pencahayaan selebrasi. |
| 6 | Piala & Sistem Partikel Sampanye | Model piala PBR metalik beserta emitter partikel semprotan sampanye untuk pembalap finis 3 besar. |
| 7 | Penonton GPU Instanced | Kerumunan tribun berbasis instancing dengan vertex shader animasi sorak-sorai yang bereaksi terhadap event balapan. |
| 8 | Asset Balapan | Starting Lights gantry, panel LED Marshal sektor, Safety Car fisik, pembatas Tecpro/ban, papan jarak pengereman `150m`/`100m`/`50m`, dan pit gantry. |

### 5.3 Konvensi Penamaan Node Baku (Blender -> Bevy)

Seluruh file `.glb` dari `assets_pipeline/` wajib memakai 16 nama node baku berikut (identik dengan `.agent/rules/super-race.md`) agar sistem binding di `super-race-client` bekerja otomatis tanpa tabel mapping manual per mobil atau sirkuit:

| Nama Node `.glb` | Kategori Aset | Perilaku Runtime Bevy |
| --- | --- | --- |
| `WHEEL_FL` | Mobil F1 | Pivot roda depan kiri: spin akselerasi + sudut kemudi. |
| `WHEEL_FR` | Mobil F1 | Pivot roda depan kanan: spin akselerasi + sudut kemudi. |
| `WHEEL_RL` | Mobil F1 | Pivot roda belakang kiri: spin akselerasi. |
| `WHEEL_RR` | Mobil F1 | Pivot roda belakang kanan: spin akselerasi. |
| `BREAKABLE_Wing_Front` | Mobil F1 | Dilepas menjadi entity rigid-body terpisah (Avian3D/Rapier3D) saat flag kerusakan sayap depan aktif. |
| `BREAKABLE_Wing_Rear` | Mobil F1 | Dilepas menjadi entity rigid-body terpisah saat flag kerusakan sayap belakang aktif. |
| `DRS_Flap` | Mobil F1 | Rotasi bukaan flap belakang berdasarkan `drs_active`. |
| `COLLIDER_Barrier` | Sirkuit / Asset Balapan | Geometri pembatas untuk benturan visual, percikan, dan pantulan puing. |
| `LIGHT_Start_01` | Starting Lights | Material emissive merah lampu start #1 dikendalikan state Race Control. |
| `LIGHT_Start_02` | Starting Lights | Material emissive merah lampu start #2 dikendalikan state Race Control. |
| `LIGHT_Start_03` | Starting Lights | Material emissive merah lampu start #3 dikendalikan state Race Control. |
| `LIGHT_Start_04` | Starting Lights | Material emissive merah lampu start #4 dikendalikan state Race Control. |
| `LIGHT_Start_05` | Starting Lights | Material emissive merah lampu start #5 dikendalikan state Race Control. |
| `LED_Marshal_Sector1` | LED Marshal | Emissive warna bendera `flags.sectors[0]` (hijau, kuning, merah, SC/VSC). |
| `LED_Marshal_Sector2` | LED Marshal | Emissive warna bendera `flags.sectors[1]` (hijau, kuning, merah, SC/VSC). |
| `LED_Marshal_Sector3` | LED Marshal | Emissive warna bendera `flags.sectors[2]` (hijau, kuning, merah, SC/VSC). |
