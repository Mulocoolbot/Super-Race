# Arsitektur Teknis Monorepo — Super Race

## 1. Struktur Monorepo & Batas Dependensi

Super Race menggunakan arsitektur monorepo Rust + Python dengan pemisahan ketat antara mesin simulasi headless (`sim-core`), jembatan Python (`py-bridge`), dan klien grafis 3D macOS (`super-race-client`).

### 1.1 Tabel Struktur Direktori

| Direktori | Peran Utama | Stack / Tooling |
| --- | --- | --- |
| `crates/sim-core` | Mesin simulasi headless murni: fisika F1, geometri & zona lintasan, 5 kompon ban, cuaca dinamis, Race Control, ekstraktor observasi relatif, `ai/` (inferensi zero-alloc + reward 3 tahap), dan `strategy/` (`DifficultyConfig`, `PreRaceStrategist`, `RaceEngineer`). | Rust murni (`serde`, `rand_chacha`, `sha2`, `thiserror`; nol Bevy/`wgpu`/PyO3). |
| `crates/py-bridge` | Binding Python dengan fisika 100% identik dengan `sim-core` untuk pelatihan Gymnasium RL dan evaluasi offline. | Rust + `pyo3` + `maturin`. |
| `crates/super-race-client` | Aplikasi desktop macOS native: rendering 3D PBR Trackmania, breakable visual destruction, TV Director runtime, HUD telemetri F1, audio worker. | Rust + Bevy ECS + Avian3D/Rapier3D + audio playback thread. |
| `ml/` | Pelatihan PPO/SAC, Race Engineer AI, TV Director offline RL, fine-tuning LoRA SLM 0.5B–1.5B, Hype Classifier, dan ekspor Piper/Kokoro ONNX TTS. | Python, Gymnasium, PyTorch, Stable-Baselines3, ONNX Runtime. |
| `assets_pipeline/` | Pipeline CLI otomatis untuk sirkuit GIS/OSM 4 lapis dan 8 kategori aset `.glb` sesuai konvensi node baku. | Blender CLI (`blender --background --python ...`) dengan `bpy`. |
| `assets/` | Keluaran aset runtime yang di-bundle ke macOS `.app/Contents/Resources/assets` (data sirkuit, `.glb`, bobot inferensi ringan terverifikasi, suara TTS). | GlTF binary `.glb`, JSON/RON track spec, bobot model kompak. |
| `docs/` | Dokumen master spesifikasi, arsitektur, dan rencana sprint. | Markdown. |
| `scripts/` | Skrip validasi lingkungan, otomasi ekspor aset, dan packaging macOS. | Bash / Python utilitas. |

### 1.2 Matriks Dependensi Searah

Tanda `YA` berarti baris boleh bergantung pada kolom. Ketidaktergantungan `sim-core` pada lapisan lain bersifat mutlak dan wajib diverifikasi pada setiap PR/sprint.

| Modul Pengimpor \ Modul Tujuan | `sim-core` | `py-bridge` | `super-race-client` | Bevy / `wgpu` / Avian3D | Python / PyTorch |
| --- | --- | --- | --- | --- | --- |
| `crates/sim-core` | - | TIDAK | TIDAK | TIDAK | TIDAK |
| `crates/py-bridge` | YA | - | TIDAK | TIDAK | TIDAK (diekspor sebagai extension Python) |
| `crates/super-race-client` | YA | TIDAK | - | YA | TIDAK |
| `ml/` | TIDAK (hanya via `py-bridge`) | YA | TIDAK | TIDAK | YA |
| `assets_pipeline/` | TIDAK | TIDAK | TIDAK | TIDAK | YA (`bpy` di dalam Blender) |

### 1.3 Model Thread Runtime (Klien macOS)

| Thread | Tanggung Jawab | Komunikasi Antar-Thread |
| --- | --- | --- |
| Main / Bevy Render Thread | Rendering 3D 60+ FPS, animasi rig/roda/flap, breakable physics visual, HUD telemetri, input pengguna. | Membaca snapshot `TelemetryFrame` terbaru via bounded channel / double buffer. |
| Simulation Fixed-Step Loop | Menjalankan `sim-core` 60 Hz deterministik + inferensi Rust 20 pembalap RL (policy sharing) + Race Control + Race Engineer AI. | Menerbitkan `TelemetryFrame` setiap tick; menerima perintah konfigurasi sesi. |
| Commentary SLM & TTS Worker | Menjalankan Hype Classifier, generasi dialog SLM 0.5B–1.5B LoRA, dan sintesis Piper/Kokoro ONNX TTS. | Menerima ringkasan event via bounded queue (drop-oldest jika antrean penuh); mengirim buffer PCM ke Audio Worker. |
| Audio Playback Worker | Mixing audio mesin prosedural, ambient sirkuit, efek tabrakan, dan antrean vokal komentator tanpa underrun. | Menerima PCM audio chunk via ring buffer lock-free. |

## 2. Determinisme & Fixed Timestep

1. **Fixed Timestep 60 Hz**: Seluruh logika fisika dan aturan balapan berjalan pada interval tetap `FIXED_DT = 1.0 / 60.0` detik (`0.016666... s`). Frame rendering Bevy yang berfluktuasi menggunakan akumulator waktu agar hasil fisika identik di berbagai perangkat keras macOS.
2. **Sub-stepping Internal**: Untuk menjaga stabilitas tabrakan pada kecepatan tinggi (di atas 90 m/s) dan respon kerb agresif, `sim-core` membagi setiap tick 60 Hz menjadi sub-step fisika internal (baseline 4 sub-step per tick, ekuivalen `240 Hz`) menggunakan parameter dt tetap `FIXED_DT / SUBSTEPS`.
3. **Seeded RNG**: Seluruh sumber keacakan (dinamika angin, intensitas hujan, variasi grip mikro, domain randomization reset) wajib menggunakan `ChaCha8Rng` dengan seed eksplisit yang disimpan di dalam state sesi sehingga balapan dapat di-replay bit-exact dari seed dan log input.
4. **Koleksi Deterministik**: Struktur grid menggunakan array berukuran tetap `[CarRuntimeState; 20]` (dan `[CarTelemetry; 20]`, `[PitBox; 10]`) serta pemetaan terurut menggunakan `BTreeMap` atau array terindeks. Deteksi tabrakan antar-mobil mengiterasi seluruh **190 pasangan unik** (`20 * 19 / 2`) secara deterministik tanpa alokasi heap di dalam hot loop `step()`. **Iterasi `HashMap` maupun `HashSet` dilarang keras di dalam komputasi fisika, pencatatan waktu, maupun Race Control.**

## 3. Skema Kontrak Tunggal `TelemetryFrame`

`TelemetryFrame` adalah satu-satunya struktur kontrak data yang diproduksi `sim-core` setiap tick dan dikonsumsi oleh `py-bridge`, Bevy renderer, Race Engineer AI, TV Director, serta Duo Komentator AI.

### 3.1 `TelemetryFrame` (Root Snapshot)

| Nama Field | Tipe Rust | Satuan / Rentang | Konsumen |
| --- | --- | --- | --- |
| `tick` | `u64` | Penghitung tick 60 Hz (`0..`) | `sim-core`, `py-bridge`, `Bevy`, `TV Director`, `Komentator` |
| `race_time_sec` | `f64` | Detik sejak lampu start padam (`>= 0.0`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `session_phase` | `SessionPhase` | Enum (`Practice`, `Q1`, `Q2`, `Q3`, `Race`, `Podium`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `difficulty` | `Difficulty` | Enum (`Easy`, `Medium`, `Hard`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `lap_preset` | `LapPreset` | Enum (`Laps5`, `Laps7`, `Laps10`, `Laps15`, `Full`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `total_laps` | `u16` | Jumlah lap terjadwal balapan | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `ambient_temp_c` | `f32` | Suhu udara ambien real-time (`0.0..=50.0 °C`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `Komentator` |
| `track_temp_c` | `f32` | Suhu aspal real-time (`5.0..=65.0 °C`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `Komentator` |
| `weather_state` | `WeatherCondition` | Enum (`Clear`, `Overcast`, `LightRain`, `HeavyRain`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `weather_radar` | `WeatherRadar` | Prakiraan probabilistik 5 lap ke depan (`[RadarForecastStep; 5]`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `weather` | `WeatherTelemetry` | Struct cuaca real-time & radar | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (hanya wetness/rain/temp), `Race Engineer`, `TV Director`, `Komentator` |
| `race_control` | `RaceControlTelemetry` | Struct status bendera & SC/VSC | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (status aktif), `Race Engineer`, `TV Director`, `Komentator` |
| `cars` | `[CarTelemetry; 20]` | Array tetap 20 mobil terindeks `car_id` (`0..20`) | Seluruh modul sesuai pembatasan field di bagian 3.4 |
| `pit_boxes` | `[PitBox; 10]` | Array tetap 10 kotak pit terindeks `team_id` (`0..10`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |

### 3.1.1 `PitBox` (Per Tim)

| Nama Field | Tipe Rust | Satuan / Rentang | Konsumen |
| --- | --- | --- | --- |
| `team_id` | `usize` | Indeks tim (`0..=9`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `s_m` | `f32` | Jarak centerline sepanjang pit lane (`m`) | `sim-core`, `Race Engineer`, `TV Director` |
| `pos` | `[f32; 2]` | Koordinat dunia `(x, y)` kotak pit (`m`) | `sim-core`, `Bevy`, `TV Director` |
| `occupied_by_car_id` | `Option<usize>` | `Some(car_id)` bila garasi/kotak pit sedang ditempati | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |

### 3.2 `WeatherTelemetry`

| Nama Field | Tipe Rust | Satuan / Rentang | Konsumen |
| --- | --- | --- | --- |
| `weather_condition` | `WeatherCondition` | Enum (`Clear`, `Overcast`, `LightRain`, `HeavyRain`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `track_wetness` | `f32` | Rasio basah lintasan (`0.0..=1.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (via `CarObservation`), `Race Engineer`, `Komentator` |
| `rain_intensity` | `f32` | Intensitas curah hujan (`0.0..=1.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (via `CarObservation`), `Race Engineer`, `Komentator` |
| `drying_line_factor` | `f32` | Progres pembentukan jalur kering di racing line (`0.0..=1.0`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `track_temp_c` | `f32` | Derajat Celsius (`5.0..=65.0`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `ambient_temp_c` | `f32` | Derajat Celsius (`0.0..=50.0`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `forecast_wetness` | `[f32; 5]` | Probabilitas/estimasi `track_wetness` untuk 1–5 lap ke depan (`0.0..=1.0`) | `Race Engineer`, `Komentator` |

### 3.3 `RaceControlTelemetry`

| Nama Field | Tipe Rust | Satuan / Rentang | Konsumen |
| --- | --- | --- | --- |
| `flags` | `RaceFlags` | Struct `{ global: TrackFlag, sectors: [SectorFlag; 3] }` | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (hanya `local_flag` via `CarObservation`), `Race Engineer`, `TV Director`, `Komentator` |
| `flags.global` | `TrackFlag` | Enum (`Green`, `Yellow`, `Vsc`, `SafetyCar`, `RedFlag`, `Checkered`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `flags.sectors` | `[SectorFlag; 3]` | Status per sektor (`Clear`, `Yellow`, `DoubleYellow`) | `sim-core`, `py-bridge`, `Bevy`, `TV Director`, `Komentator` |
| `start_lights_lit` | `u8` | Jumlah lampu start merah menyala (`0..=5`) | `sim-core`, `Bevy`, `TV Director`, `Komentator` |
| `wet_race_declared` | `bool` | `true` jika kewajiban 2 kompon kering digugurkan | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `drs_globally_enabled` | `bool` | `true` mulai lap 3 saat trek kering dan tidak ada SC/VSC/Red Flag | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` (via `CarObservation`), `Race Engineer`, `Komentator` |
| `safety_car_active` | `bool` | `true` saat Safety Car fisik berada di lintasan | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `vsc_delta_target_sec` | `f32` | Batas delta waktu positif saat VSC aktif (`>= 0.0`) | `sim-core`, `py-bridge`, `RL Driver` (via `CarObservation`), `Race Engineer`, `Bevy` |

### 3.4 `CarTelemetry` (Per Mobil)

| Nama Field | Tipe Rust | Satuan / Rentang | Konsumen |
| --- | --- | --- | --- |
| `car_id` | `usize` | Indeks mobil (`0..=19`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `team_id` | `usize` | Indeks tim (`0..=9`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `teammate_car_id` | `usize` | Indeks rekan setim (`0..=19`, simetris, `!= car_id`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `car_number` | `u8` | Nomor mobil unik untuk seluruh 20 mobil | `sim-core`, `Bevy`, `TV Director`, `Komentator` |
| `tcam_color` | `TCamColor` | Enum (`Primary` Hitam untuk Car #1, `Secondary` Kuning Stabilo untuk Car #2) | `sim-core`, `Bevy`, `TV Director` |
| `position` | `u8` | Posisi balapan live (`1..=20`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `lap` | `u16` | Nomor lap saat ini (`>= 1`) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `Komentator` |
| `sector` | `u8` | Sektor aktif (`1..=3`) | `sim-core`, `py-bridge`, `Bevy`, `TV Director`, `Komentator` |
| `s_distance` | `f32` | Jarak sepanjang centerline sirkuit (`m`, `0.0..track_len`) | `sim-core`, `py-bridge`, `Race Engineer`, `TV Director` |
| `lateral_offset` | `f32` | Offset tegak lurus dari centerline (`m`, negatif kiri / positif kanan) | `sim-core`, `py-bridge`, `RL Driver`, `TV Director` |
| `speed_mps` | `f32` | Kecepatan longitudinal (`m/s`, `>= 0.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `TV Director`, `Komentator` |
| `throttle` | `f32` | Input gas (`0.0..=1.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `TV Director` |
| `brake` | `f32` | Input rem (`0.0..=1.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `TV Director` |
| `steer` | `f32` | Input setir ternormalisasi (`-1.0..=1.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` |
| `gear` | `u8` | Gigi transmisi (`0` netral/mundur, `1..=8` maju) | `sim-core`, `Bevy`, `TV Director`, `Komentator` |
| `rpm` | `f32` | Putaran mesin (`rpm`, `0.0..=15000.0`) | `sim-core`, `Bevy`, `TV Director` |
| `drs_available` | `bool` | Mobil lolos deteksi `< 1.0 s` dan DRS diizinkan | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Komentator` |
| `drs_active` | `bool` | Flap DRS sedang terbuka secara aktif | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `TV Director`, `Komentator` |
| `tyre_compound` | `TyreCompound` | Enum (`Soft`, `Medium`, `Hard`, `Intermediate`, `FullWet`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `Komentator` |
| `tyre_wear` | `f32` | Sisa umur ban (`1.0` baru hingga `0.0` habis) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `Komentator` |
| `tyre_temp_c` | `f32` | Suhu rata-rata permukaan ban (`5.0..=165.0 °C`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `Komentator` |
| `tactical_directive` | `TacticalDirective` | Enum (`Manual { tempo, focus }`, `Auto`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `effective_style_vec` | `[f32; 5]` | `[aggression, tyre_care, wet_skill, late_brake, defence]` (`0.0..=1.0`) | `sim-core`, `py-bridge`, `RL Driver`, `Bevy`, `Race Engineer` |
| `fuel_kg` | `f32` | Sisa bahan bakar (`kg`, `0.0..=110.0`) | `sim-core`, `py-bridge`, `RL Driver`, `Race Engineer`, `Bevy` |
| `surface_zone` | `SurfaceZone` | Enum (`CleanAsphalt`, `RubberedLine`, `WetLine`, `Kerb`, `Grass`, `GravelTrap`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `TV Director`, `Komentator` |
| `slip_angle_rad` | `f32` | Sudut slip lateral ban/kendaraan (`rad`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver` |
| `track_limits_warnings` | `u8` | Jumlah pelanggaran track limits kumulatif | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `penalty_sec` | `f32` | Akumulasi penalti waktu aktif (`s`, kelipatan `5.0`) | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `gap_to_leader_sec` | `f32` | Selisih waktu terhadap P1 (`s`, `>= 0.0`) | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `interval_ahead_sec` | `f32` | Selisih waktu terhadap mobil tepat di depan (`s`, `>= 0.0`) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `TV Director`, `Komentator` |
| `in_pit` | `bool` | `true` ketika mobil berada di dalam pit lane atau kotak pit | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `is_teammate_in_pit` | `bool` | `true` ketika rekan setim sedang berada di pit lane/kotak pit (kesiapan *double-stack*) | `sim-core`, `py-bridge`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `blue_flag_active` | `bool` | `true` ketika *backmarker* didekati mobil lebih cepat di lap lebih depan dalam rentang `<= 1.2 detik` | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `TV Director`, `Komentator` |
| `pit_stops` | `u8` | Total pit stop yang sudah diselesaikan | `sim-core`, `Bevy`, `Race Engineer`, `Komentator` |
| `damage_flags` | `u16` | Bitmask kerusakan (`0x01` sayap depan, `0x02` sayap belakang, `0x04` suspensi) | `sim-core`, `py-bridge`, `Bevy`, `RL Driver`, `Race Engineer`, `TV Director`, `Komentator` |
| `dnf` | `bool` | `true` apabila mobil tersingkir permanen | `sim-core`, `Bevy`, `Race Engineer`, `TV Director`, `Komentator` |
| `world_pos_xyz` | `[f32; 3]` | Koordinat dunia `(x, y, z)` meter (`Bevy` Y-up) | **HANYA** `Bevy`, `TV Director`, dan visualisasi. **DILARANG** masuk observasi `RL Driver`. |
| `world_yaw_rad` | `f32` | Orientasi yaw absolut dunia (`rad`, `-PI..=PI`) | **HANYA** `Bevy`, `TV Director`, dan visualisasi. **DILARANG** masuk observasi `RL Driver`. |

### 3.5 Skema `CarObservation` (`OBS_DIM = 31`, Relatif Penuh Tanpa Koordinat Dunia)

`CarObservation` adalah struct **terpisah secara tipe dan memori** dari `TelemetryFrame` dengan array tetap `values: [f32; 31]`. Ekstraktor di `crates/sim-core` hanya membaca state relatif ego-kendaraan dan **tidak memiliki field maupun akses ke** `world_pos_xyz`, `world_yaw_rad`, atau koordinat absolut `(x, y)`. Uji unit otomatis di `sim-core` wajib memverifikasi bahwa translasi atau rotasi global lintasan menghasilkan vektor `CarObservation` yang identik.

| Indeks | Fitur (`CarObservation`) | Rentang | Keterangan |
| --- | --- | --- | --- |
| `0..11` | `raycast_distances` | `[0.0, 1.0]` | 11 sensor raycast jarak relatif ke batas garis putih / mobil lawan (maks `120 m`). |
| `11..14` | `lookahead_curvature` | `[-1.0, 1.0]` | Kurvatur lintasan pada `30 m`, `80 m`, `150 m` ke depan. |
| `14` | `speed_norm` | `[0.0, 1.0]` | Kecepatan longitudinal ternormalisasi (`speed_mps / 105.0`). |
| `15` | `slip_angle_norm` | `[-1.0, 1.0]` | Sudut slip lateral (`slip_angle_rad / 0.5`). |
| `16` | `lateral_offset_norm` | `[-1.0, 1.0]` | Offset lateral terhadap setengah lebar lintasan lokal. |
| `17` | `heading_error_norm` | `[-1.0, 1.0]` | Selisih arah mobil terhadap tangen centerline lokal (`/ PI`). |
| `18` | `tyre_remaining_life` | `[0.0, 1.0]` | Sisa umur ban (`1.0` baru .. `0.0` habis). |
| `19` | `tyre_temp_delta_norm` | `[-1.0, 1.0]` | Deviasi suhu ban dari titik tengah jendela optimal kompon (`/ 45.0`). |
| `20` | `effective_grip_norm` | `[0.0, 1.0]` | Grip efektif saat ini (`/ 1.15`). |
| `21` | `track_wetness` | `[0.0, 1.0]` | Kebasahan lintasan lokal. |
| `22` | `drs_available` | `{0.0, 1.0}` | Hak aktivasi DRS di zona saat ini. |
| `23` | `drs_active` | `{0.0, 1.0}` | Status bukaan flap DRS saat ini. |
| `24` | `track_temp_norm` | `[0.0, 1.0]` | Suhu aspal ternormalisasi (`track_temp_c / 65.0`). |
| `25` | `ambient_temp_norm` | `[0.0, 1.0]` | Suhu udara ternormalisasi (`ambient_temp_c / 50.0`). |
| `26..31` | `effective_style_vec` | `[0.0, 1.0]` | 5D conditioning vector `[aggression, tyre_care, wet_skill, late_brake, defence]`. |

### 3.6 Matriks Validasi Konsumen AI

| Sistem AI | Kontrak Input | Field Wajib Terverifikasi |
| --- | --- | --- |
| **RL Driver (20 Pembalap)** | `CarObservation` (terpisah dari `TelemetryFrame`) | Fitur relatif ego + 11 sensor raycast ke batas lintasan & 19 lawan; **nol** koordinat absolut (`world_pos_xyz`, `world_yaw_rad`, `(x, y)` dilarang). |
| **Race Engineer AI** | `TelemetryFrame` | `tyre_wear`, `tyre_temp_c`, `tyre_compound`, `fuel_kg`, `track_wetness`, `forecast_wetness` (1–5 lap), `gap_to_leader_sec`, `interval_ahead_sec`, `pit_stops`. |
| **AI TV Director** | `TelemetryFrame` | `s_distance`, `position`, `interval_ahead_sec`, `speed_mps`, `drs_active`, `damage_flags`, `flags`, `world_pos_xyz`. |
| **Duo Komentator AI** | `TelemetryFrame` | `lap`, `sector`, `track_limits_warnings`, `penalty_sec`, `dnf`, `in_pit`, `weather_condition`, `flags`. |

## 4. Strategi Asset & Model Path Resolution (macOS `.app`/`.dmg`)

Untuk menjamin biner `super-race-client` bekerja konsisten baik saat dijalankan lewat `cargo run --release` maupun ketika dibungkus ke dalam `SuperRace.app` di dalam berkas `.dmg`, seluruh pemuatan aset dan bobot model wajib melalui satu fungsi resolver terpusat berbasis `std::env::current_exe()`:

1. **Prioritas 1 — Environment Override**: Jika variabel lingkungan `SUPER_RACE_ASSETS_DIR` terisi dan direktori tersebut ada, gunakan path itu. Diperuntukkan bagi pengujian CI, evaluasi headless, dan debugging aset eksternal.
2. **Prioritas 2 — Bundle macOS `.app`**: Ambil direktori induk dari `std::env::current_exe()` (misalnya `SuperRace.app/Contents/MacOS`), lalu periksa `<exe_dir>/../Resources/assets`. Jika direktori tersebut ada, gunakan sebagai root aset resmi.
3. **Prioritas 3 — Fallback Pengembangan**: Jika kedua path di atas tidak ditemukan, periksa `<cwd>/assets` dan telusuri naik dari `<exe_dir>` menuju direktori workspace (`<workspace_root>/assets`) agar perintah `cargo run --release` dari root monorepo maupun subdirektori crate tetap berjalan tanpa konfigurasi tambahan.
4. **Kegagalan Eksplisit**: Jika seluruh kandidat gagal, aplikasi wajib mengembalikan error diagnostik yang menyebutkan seluruh path yang sudah diperiksa (dilarang jatuh diam-diam ke aset kosong atau panic tanpa konteks).

Struktur runtime yang diharapkan di bawah root `assets/`:

| Subdirektori | Isi |
| --- | --- |
| `assets/tracks/<track_id>/` | File geometri `.glb`, definisi centerline/sektor/surface zone, dan metadata kamera statis. |
| `assets/vehicles/` | Mesh `.glb` mobil F1 modular breakable (budget LOD0 **20.000–30.000 tris/mobil**), **10 tekstur livery tim** (dipadukan dengan nomor mobil & warna T-Cam Hitam/Kuning Stabilo), Safety Car, dan driver hybrid rig. |
| `assets/props/` | Starting lights, LED marshal, kerb/barrier modular, papan jarak pengereman, podium, piala, dan penonton instanced. |
| `assets/models/` | Bobot inferensi ringan hasil pelatihan `ml/` (`driver_policy.json` untuk 20 pembalap F1 RL *policy sharing* `[31->128->128->4]` `Tanh` dan `surrogate_model.json` `[14->64->64->3]` `ReLU` dengan verifikasi SHA-256 kanonis, total `< 500 KB`). |
| `assets/models/rl/` | Direktori cadangan arsip/varian model RL multi-sirkuit bila diperluas pada sprint berikutnya. |
| `assets/models/director/` | Bobot model AI TV Director dan konfigurasi anti-jitter. |
| `assets/models/commentary/` | Bobot SLM 0.5B–1.5B LoRA terkuantisasi, Hype Classifier, dan suara Piper/Kokoro ONNX TTS. |
| `assets/models/3d/` | 8 berkas `.glb` hasil pipeline Blender CLI (`track_monza`, `car_f1_modular`, `driver_f1`, `podium_gp`, `trophy_gp`, `crowd_pack`, `props_race_pack`, `pit_and_debris`) beserta `asset_manifest.json` (SHA-256). |
| `assets/models/strategy/` | Bobot final `strategist_policy.json` hasil ko-evolusi Sprint 4.5 dan parameter kalibrasi `Medium`/`Easy`. |
| `assets/locales/` | Kamus lokalisasi `id.json` dan `en.json` untuk sistem i18n reaktif (`LocalizationStore` + `LocalizedText`). |

## 5. One-Way Authoritative Crash Boundary

Arsitektur tabrakan dan kerusakan memisahkan fisika deterministik di `sim-core` dari efek visual/audio di Bevy melalui batas data satu arah (*zero-heap*):

```text
SimWorld (60 Hz / 240 Hz sub-step)
  └─> CrashTelemetrySnapshot (#[repr(C)] Copy, ~6,8 KB, zero-heap)
        └─> SimFrameBridge (Double-Buffer In-Place)
              ├─> Bevy Crash Visuals (blendshape, camber/toe, puncture wobble, asap, Tecpro)
              ├─> Two-Speed Debris Settlement (In-View 60 Hz / Off-View fast_forward_settle)
              ├─> Track Marshal 3D Visuals (4 klip animasi + carrying_slot)
              └─> 3-Layer Impact SFX (Audio Playback Worker)
```

### 5.1 Kontrak Fixed-Size (`crates/sim-core/src/telemetry/crash.rs`)

| Tipe | Kapasitas | Peran |
| --- | --- | --- |
| `FixedBuf<T, N>` | Generik tetap `N` | Buffer *stack-allocated* `#[repr(C)] Copy` tanpa alokasi heap di hot loop. |
| `ImpactTelemetry` | 20 mobil | Vektor impuls, lokasi kontak, energi serapan, dan metrik tabrakan per mobil. |
| `DamageEvent` | 16 / tick | Kejadian kerusakan diskret untuk memicu serpihan, deformasi, dan audio tabrakan. |
| `PartRepairEvent` | 8 / tick | Kejadian perbaikan komponen (misalnya ganti hidung di pit lane). |
| `TrackHazard` | 64 aktif | Bahaya aktif di lintasan (`SharpCarbonField`, `DetachedWingOrBody`, dsb.). |
| `MarshalTask` | 16 aktif | Penugasan pembersihan *hazard* dan jalur gerak karakter *Track Marshal*. |
| `CrashTelemetrySnapshot` | ~6,8 KB total | Agregat satu tick yang disalin *in-place* ke buffer belakang `SimFrameBridge`. |

### 5.2 Pemisahan Otoritas Sprint 3 vs Sprint 4

1. **Sprint 3 (Konsumen Visual + Hook Dasar)**: `sim-core` menyediakan kontrak `CrashTelemetrySnapshot` dan *basic collision hook*. Klien Bevy bertindak murni sebagai konsumen satu arah: *blendshape* deformasi, kemiringan *camber/toe*, *puncture wobble*, asap *coolant/oil*, geseran *Tecpro*, *Lightweight 6-DoF Debris Solver* + PBD *FIA Wheel Tether* (`1.05 m`), *Two-Speed Settlement* (*In-View* 60 Hz vs *Off-View* `fast_forward_settle`), *3-Layer Impact SFX*, dan karakter 3D *Track Marshal* (4 klip animasi + `carrying_slot`).
2. **Sprint 4 (Fisika Tabrakan Otoritatif)**: Otoritas penuh dipusatkan di `sim-core` — penyerapan energi (penurunan restitusi saat karbon patah), torsi titik kontak 3D, *wheel-to-wheel launch impulse*, *14-Zone Stress Propagation* (suspensi bengkok, *downforce* hilang asimetris, radiator/oli bocor, *slow puncture/blowout*, DNF *wheel tether*), efek sekunder `TrackHazard` (*puncture* dari `SharpCarbonField`, kerusakan sekunder + *secondary deflection* dari `DetachedWingOrBody`), *Race Control Marshal FSM* (`Local Yellow` → `VSC` → `Safety Car` → `Red Flag`), dan 4 fitur observasi *hazard* & status kerusakan mobil untuk AI.

## 6. On-View Rendering Pipeline & Trackmania PBR

Klien `crates/super-race-client` menargetkan 60 FPS stabil pada macOS Metal (`render_scale 0.80`, di bawah 250 *draw calls*) dengan memisahkan penyimpanan riwayat visual dari siklus render aktif.

### 6.1 Pemisahan Data-Visual & Culling

- **`TrackSectorChunk` (200 m)**: Geometri lintasan, props, penonton, dan efek permukaan dipartisi menjadi *chunk* sepanjang `200 m` yang masing-masing membawa `sector_index`.
- **`VisualHistoryStore`**: Menyimpan riwayat persisten di luar scene graph aktif — `4.000` entri *skidmark* (*ring buffer*), `512` `DebrisRecord`, dan pemetaan `sector_index` per *chunk* `200 m`.
- **`OnViewCullable`**: Entitas di luar POV aktif disuspend dari pembaruan CPU dan pengajuan *draw call* GPU, tetapi buffer/mesh tetap bertahan di VRAM agar *hard cut* kamera TV Director berlangsung instan tanpa stutter upload.

### 6.2 Tiered Draw Distance & Post-Processing

| Parameter | Spesifikasi |
| --- | --- |
| Base Draw Distance Tier | `Near: 250 m`, `Mid: 450 m`, `Far: 700 m` (dikendalikan `UserSettings.graphics`). |
| Rasio Kelas Objek | Props / Debris / Crowd: `0.45×`, Environment: `0.75×`, Mobil / Aspal: `1.00×`. |
| Fog & DoF | `DistanceFog` linear pada `65%–98%` jarak pandang aktif; `DepthOfField` mode `Gaussian`. |
| Material Aspal | *Dynamic Asphalt* via `MaterialExtension<StandardMaterial>` membaca vertex color `Color` RGBA: `R` (*racing/drying line*), `G` (*puddle basin*), `B` (*edge wear*), `A` (*macro variation*). |
| Pencahayaan & Tone | *Dual-Cubemap IBL* (tanpa SSR berat), `Tonemapping::AcesFitted`, `Bloom::NATURAL` (`prefilter.threshold = 1.25`), 3 *shadow cascades*, *contact shadow quad*. |
| Buffer Tunggal Pra-Alokasi | *Rain Spray* (`1.600` *quad* + *proximity fade*), *Skidmarks* (`4.000` *ring buffer*), *Glowing Brake Discs* HDR, dan *Floor Sparks*. |

## 7. Single-Camera Virtual Rig

Seluruh sudut pandang balapan dikelola oleh satu entitas kamera virtual (`CameraRig`) untuk menjaga konsistensi post-processing, *culling*, dan biaya GPU:

| Tahap Jadwal Bevy | Tanggung Jawab `CameraRig` |
| --- | --- |
| `FixedUpdate` (60 Hz) | Membaca snapshot `TelemetryFrame` & `CrashTelemetrySnapshot` dari `SimFrameBridge`; memperbarui `CameraRig.director_cmd`. |
| `Update` (per render frame) | Interpolasi posisi, evaluasi pegas *2nd-order* G-force 3 sumbu + *hard clamp* kokpit, *look-to-apex*, transparansi opsional `HALO_CenterPillar`, histeresis `DRIVER_Head`, serta eksekusi culling `OnViewCullable`. |

- **4 Mode Kamera**: `Broadcast` (sub-mode `TracksidePan`, `Helicopter`, `OnboardTCam`, `NoseCam`), `3rd Person Wide`, `3rd Person Mid`, dan `1st Person Kokpit`.
- **Kebijakan Transisi**: *Local-Space Quintic Smootherstep* (`0.38 s`) untuk perpindahan antar POV pada mobil yang sama; *Hard Cut* instan untuk sudut jauh atau pergantian target mobil.
- **Kontrak `CameraRig.director_cmd`**: Pada Sprint 3 diisi oleh `HeuristicDirectorStub`; pada Sprint 5 digantikan langsung oleh **Predictive Lookahead AI TV Director** (MLP `[128, 128]` Rust) tanpa mengubah antarmuka rig, transisi, maupun pipeline *On-View*.

## 8. Settings & Reactive i18n Bus

Konfigurasi pengguna dan lokalisasi berjalan melalui bus reaktif tunggal tanpa *restart* aplikasi:

```text
~/Library/Application Support/SuperRace/settings.json (atomik, <= 64 KB, sanitasi is_finite, auto-recover korup)
  └─> Resource UserSettings { Graphics, Sounds, Language }
        └─> Event SettingsApplied (penerapan real-time dalam 1 frame)
              ├─> Graphics (render_scale, draw distance tier, DoF, HALO_CenterPillar)
              ├─> Sounds (bus mixer Audio Playback Worker & level komentator)
              ├─> Language (LocalizationStore -> assets/locales/{id,en}.json -> LocalizedText { key, args })
              └─> Broadcast ML Runtime Sprint 5 (bahasa aktif id/en + volume TTS komentator)
```

- **Anti-Hardcode**: Seluruh teks UI (Home Screen, Settings, Quick Race, Career Mode, dan HUD) wajib memakai komponen `LocalizedText { key, args }`. Pengujian otomatis memverifikasi paritas 100% kunci dan *placeholder* antara `assets/locales/id.json` dan `assets/locales/en.json`.

## 9. Blender CLI Asset Pipeline (`assets_pipeline/`)

Pipeline aset menggunakan prinsip *Single Source of Truth*: skrip generator membaca parameter langsung dari data runtime (`assets/tracks/*.json` dan `assets/roster.json`) dan dieksekusi headless via `assets_pipeline/build_all_assets.py` menggunakan `blender --background --factory-startup`.

```text
assets/tracks/*.json + assets/roster.json
  └─> assets_pipeline/build_all_assets.py (blender --background --factory-startup)
        ├─> gen_01 .. gen_08 (8 kategori .glb + 10 livery tim)
        └─> qa_validator.py
              └─> asset_manifest.json (SHA-256 seluruh artefak)
```

| Skrip Generator | Keluaran `.glb` | Fokus Validasi Utama |
| --- | --- | --- |
| `gen_01` | `track_monza.glb` | Centerline/zona sesuai `assets/tracks/monza.json`, *vertex color* RGBA *Dynamic Asphalt*, *chunk* `200 m`. |
| `gen_02` | `car_f1_modular.glb` | Node wajib (`WHEEL_*`, `BREAKABLE_*`, `DRS_Flap`, `HALO_CenterPillar`), 10 *livery* dari `roster.json`, LOD0 `20k–30k` tris. |
| `gen_03` | `driver_f1.glb` | Rig pengemudi (`DRIVER_Head`) dan `MARSHAL_Rig` (4 klip animasi + `carrying_slot`). |
| `gen_04` | `podium_gp.glb` | Struktur podium balapan dan anchor selebrasi. |
| `gen_05` | `trophy_gp.glb` | Model piala GP dengan material PBR metalik. |
| `gen_06` | `crowd_pack.glb` | Variasi penonton ringan untuk GPU *instancing*. |
| `gen_07` | `props_race_pack.glb` | Starting lights, LED marshal, *Tecpro*, papan jarak pengereman, dan props tepi lintasan. |
| `gen_08` | `pit_and_debris.glb` | Peralatan 10 `PitBox` dan potongan serpihan karbon untuk *6-DoF Debris Solver*. |

## 10. Physics-Grounded Multi-Agent AI Bus (Sprint 4.5 & 5)

Seluruh subsistem AI pelatihan dan siaran terhubung ke ground-truth fisika `sim-core` melalui satu bus semantik terpadu:

```text
Sprint 4: sim-core (14-Zone Stress, TrackHazard, Marshal FSM, Deterministic Safety & Rule Shield)
  └─> Sprint 4.5: Dual Co-Evolution Unbounded Mastery Loop (AI Racer + AI Strategist)
        ├─> Bobot produksi: driver_policy.json, surrogate_model.json,
        │                   strategist_policy.json (+ Medium/Easy), model_manifest.json
        └─> harvest_replays.py -> 3.600 arsip .srr + harvest_index.parquet ──┐
                                                                             ▼
        Coverage Matrix Tracker + Combinatorial Counterfactual Synthesizer (py-bridge)
          └─> grounding_verifier.py (~185k–260k sel valid pasca-pruning)
                ├─> 200k–400k+ pasangan JSONL bilingual (id/en) -> LoRA Komentator
                ├─> 12M–30M+ langkah lookahead -> TV Director MLP [128, 128]
                └─> Trigger khusus player_team_id -> AI Team Radio

Runtime Sprint 5:
TelemetryFrame + CrashTelemetrySnapshot
  └─> broadcast/event_feed.rs (18 PhysicsEventKind prioritas 1–4, coalescing 0.45 s, Hybrid Hype Classifier)
        ├─> Predictive Lookahead AI TV Director (MLP [128, 128] Rust, lookahead 4 s, anti-whiplash 3 s, anti-sector-thrashing)
        │     └─> CameraRig.director_cmd (menggantikan HeuristicDirectorStub)
        ├─> Duo Komentator AI (0.5B–1.5B LoRA id/en GGUF + Piper/Kokoro ONNX TTS, Comms Sync + UserSettings)
        └─> AI Team Radio (khusus player_team_id, sinkron Race Engineer & UserSettings)
```

### 10.1 Dual Co-Evolution Unbounded Mastery Loop (Sprint 4.5)

- **Konfigurasi Tunggal & Topologi Modul**: `ml/master_training/config.yaml` (`schema_version = 1`) mengendalikan `orchestrator.py`, `checkpoint_store.py`, `racer_trainer.py`, `strategist_trainer.py`, `certification_gate.py`, `kaggle_offload.py`, `export_models.py`, `verify_parity.py`, dan `harvest_replays.py`.
- **Reward AI Racer (60 Hz) & Kurikulum Fisika Penuh**: 6 komponen reward — progres ternormalisasi $v_{\text{ref}}$ & `air_density_norm` ($\rho_{\text{rel}}$) + skala `TacticalDirective`, *shaping* termal 5 kompon ban, *racecraft* anti-*overtake farming* (`cooldown 15 s`), penalti intervensi Rule Shield hibrida (bobot diskret per bit `ShieldedAction.active_flags` + L2 jarak aksi mentah vs Shield, $\lambda = 0.65$), penghindaran `TrackHazard` ($\Phi_{\text{prox}}$ + bonus lolos bersih `+0.35` + penalti kontak `-3.5/-6.0`), serta stabilitas & *limp-home* `Wounded Car` (target kecepatan proporsional $\delta_{\text{dmg}}$, penalti *yaw*/osilasi kemudi, bonus pit `+2.50`). Kurikulum mencakup **24 sirkuit F1** + `30%` sirkuit `ProceduralTrackGenerator`, *Wounded Car* `22%`, dan `TrackHazard` `28%`.
- **Mekanisme *"What to Take & What to Don't"***:
  - **AI Racer (`racer_trainer.py`)**: *State-Masked Golden Anchor* ($\beta_0 = 0.08$, *cosine ramp* `60 m`, *unfreeze* lokal `3.5 s`), **Cross-Sector Boundary Re-Projection** ($\mu_{\text{phys}} < 0$ atau `local_stall_gens >= 2` → *Golden Eviction* ekor Sektor $k-1$ sepanjang `4.5 s` + *targeted reset* `7.0 s` di hulu), dan *Multi-Candidate Policy Distillation* dari 3 cabang spesialis (`wet_and_wounded`, `street_and_hazard`, `high_speed_thin_air_pack`).
  - **AI Strategist (`strategist_trainer.py`)**: *Auto-Refit Stint Surrogate* (MAE `< 0.15 s/lap` tiap promosi `driver_champion`), **Cross-Stint Re-Projection** (*local stint feasibility check* vs *eviction* Stint $k-1$ dari `Regime-Masked Golden Strategy Archive` + *joint beam search* terverifikasi `sim-core` + `Strategic Hard-Negative Pool` `16.384` entri), target `0%` *strategic dumb mistakes* pada `Hard` (5 kategori: *late rain crossover*, *tyre cliff*, *pre-rain dry pit trap*, *unnecessary double-stack*, *irrational nose change*), dan kalibrasi `Medium` (`tau 0.45`, lag `1 lap`) serta `Easy` (`tau 1.10`, lag `2 lap`) di atas bobot `Hard` + `LegalStrategyValidator`.

### 10.2 Master Training Storage & Safety Boundary

Pisahkan ruang eksperimen non-Git dari bobot produksi tersertifikasi secara ketat:

```text
runs/sprint4_5/ (non-Git, terdaftar di .gitignore)
  ├─> staging/gen_G/          (sandbox kandidat generasi G)
  │     ├─[Regresi Golden]──> Hard Discard Rollback:
  │     │                       early-abort -> append telemetry/discarded.jsonl
  │     │                       -> hapus total staging/gen_G/
  │     │                       -> naikkan local_stall_gens (champion/ tak tersentuh)
  │     └─[Lulus Evaluasi]──> champion_next/
  │                             -> tulis master_state.json (SHA-256) + 6 artefak inti
  │                             -> fsync
  │                             -> backup champion/ -> champion_prev/
  │                             -> atomic rename champion_next/ -> champion/
  └─> wheel_cache/            (cache wheel Linux py-bridge berkunci SHA-256 sumber Rust)

assets/models/ (bobot produksi tersertifikasi, hanya ditulis export_models.py secara atomik)
  ├─> driver_policy.json
  ├─> surrogate_model.json
  ├─> strategist_policy.json
  └─> model_manifest.json
```

- **Invarian keselamatan**: `champion/` hanya pernah berubah melalui *atomic rename* setelah `fsync` penuh dan verifikasi SHA-256 `master_state.json` + 6 artefak inti. `champion_prev/` selalu menyimpan satu generasi tersertifikasi sebelumnya untuk pemulihan instan.
- **Hard Discard Rollback**: setiap regresi pada sel *golden* langsung menghentikan evaluasi (*early-abort*), mencatat metadata kegagalan ke `telemetry/discarded.jsonl`, menghapus total `staging/gen_G/`, dan menaikkan penghitung `local_stall_gens` tanpa memodifikasi `champion/`.

### 10.3 Cross-Platform Training Topology (Local Chunked & Kaggle GPU Offload)

Kedua backend eksekusi berbagi skema direktori `champion/` identik (`master_state.json` ber-SHA-256 + 6 artefak inti) sehingga sesi pelatihan dapat berpindah mulus antara CPU lokal dan GPU offload:

```text
MacBook Pro CPU (Lokal)                        Kaggle GPU (Offload)
  --chunk-minutes 45 (margin 3 mnt)              kaggle_offload.py
  --max-threads 6                                  ├─> bundel champion/ + kode Rust
  SIGINT/SIGTERM graceful flush                    ├─> wheel_cache/ (Linux py-bridge, SHA-256 Rust)
  thermal cooldown 20 s                            ├─> batas wall-clock 480 menit
        │                                          └─> --auto-chain hingga certified == true
        └─────── sinkronisasi champion/ identik ───────┘
                  (verifikasi SHA-256 saat unggah & unduh)
```

- **Mode Lokal (`Chunked Auto-Resume`)**: jalankan dengan `--chunk-minutes 45` (margin flush `3 menit`), `--max-threads 6`, penanganan sinyal `SIGINT`/`SIGTERM` untuk *graceful flush* ke *checkpoint* terakhir, dan jeda *thermal cooldown* `20 s` antar *chunk*.
- **Mode Offload GPU (`Kaggle CLI Auto-Chaining`)**: `kaggle_offload.py` membundel state `champion/` beserta sumber Rust, menggunakan ulang wheel Linux `py-bridge` di `wheel_cache/` berdasarkan SHA-256 sumber Rust, menjaga batas *wall-clock* `480 menit`, memverifikasi SHA-256 seluruh berkas unduhan sebelum promosi lokal, dan memicu `--auto-chain` berulang hingga `certified == true`.

### 10.4 PyTorch–Rust Parity & Latency Gate

Seluruh bobot kandidat wajib melewati gerbang sertifikasi dan paritas sebelum masuk ke `assets/models/`:

```text
certification_gate.py
  (24 sirkuit F1 + 20 sirkuit prosedural unseen × 3 batch seed acak beruntun)
  ├─> 5 Pilar Gerbang Keras:
  │     1. 0% solo dumb, 0% hard rule violations
  │     2. 0% Turn 1 deadlock
  │     3. 100% wounded limp-home pit
  │     4. >= 99.5% hazard avoidance
  │     5. 0% Hard strategic dumb, Hard > Medium > Easy
  ├─[Gagal]──> failure_records[] -> umpan balik langsung ke re-proyeksi
  └─[Lulus]──> export_models.py (ekspor atomik ke assets/models/)
                 ├─> driver_policy.json
                 ├─> surrogate_model.json
                 ├─> strategist_policy.json
                 └─> model_manifest.json
                       └─> verify_parity.py (512 vektor)
                             └─> cargo test --release -p sim-core --test model_parity
                                   (max_abs_diff < 1e-4, 0 NaN/Inf,
                                    0 alokasi heap, < 0.70 ms/step untuk 20 mobil + Strategist)
```

### 10.5 `.srr` Replay Bus & `harvest_index.parquet` (Sprint 4.5 → Sprint 5)

Pasca-sertifikasi, `harvest_replays.py` memanggil penulis paralel Rust `crates/py-bridge/src/replay_writer.rs` untuk memanen `150` balapan/sirkuit × `24` GP (`3.600` balapan, estimasi `~7–9 GB`) dalam format biner **`.srr` (Super Race Replay v1)** *Dual-Rate Chunked 60 s*:

```text
┌──────────────────────┬────────────────────────────────────┬────────────────────────────────────┬────────────────────────────────────┐
│ Header (64 B)        │ Zstd Metadata Block                │ 60 s Dual-Rate Chunks (zstd 6)     │ Seek Footer (48 B/chunk) + 16 B    │
│ magic "SRR1", v1,    │ self-contained anti-halusinasi     │ - 2 Hz: DenseFrameHeader (32 B),   │ - SrrChunkIndexEntry (48 B/chunk): │
│ race_seed, offsets,  │ (sirkuit, roster, cuaca, strategi, │   20x CompactCarState (56 B),      │   offset, tick, len, chunk_crc32   │
│ total damage & radio │ seed)                              │   SparseImpactEntry (88 B)         │ - SrrFooterTrailer (16 B):         │
│                      │                                    │ - 60 Hz lossless (EventRecordHdr): │   footer_crc32, metadata_crc32,    │
│                      │                                    │   Damage, Hazard, Radio, Marshal,  │   footer_len, end magic "1RRS"     │
│                      │                                    │   SemanticMilestone, PartRepair    │                                    │
└──────────────────────┴────────────────────────────────────┴────────────────────────────────────┴────────────────────────────────────┘
```

#### Kontrak Alignment Biner `.srr` v1 (Rust `#[repr(C)]` <-> NumPy `align=False`)

Seluruh record diserialisasi secara *little-endian* eksplisit (**100% safe Rust**, tanpa `unsafe` transmute) dan dijaga oleh *compile-time* (`crates/py-bridge/src/replay_writer.rs`) serta *import-time size assertions* (`ml/broadcast/srr_reader.py`) agar bebas *hidden padding* pada `x86_64` maupun Apple Silicon `arm64`:

| Struktur Biner | Ukuran Eksak | Kontrak Field & Integritas |
| :--- | :---: | :--- |
| **`SrrFileHeader`** | `64 B` | Magic `"SRR1"`, versi `1`, `race_seed`, `metadata_offset = 64`, `footer_offset`, total *damage* & *radio*. |
| **`SrrChunkIndexEntry`** | `48 B` | Kelipatan 8-byte alami + menyematkan **`chunk_crc32: u32`** atas byte terkompresi *chunk* untuk validasi O(1) sebelum dekompresi Zstd. |
| **`SrrFooterTrailer`** | `16 B` | `footer_crc32`, `metadata_crc32`, `footer_len`, dan *end magic* **`"1RRS"`** untuk deteksi file terpotong (*truncation*). |
| **`ChunkPayloadHeader`** | `16 B` | `dense_frame_count`, `car_count (20)`, `event_count`, `sparse_impact_count`, dan `events_offset`. |
| **`DenseFrameHeader`** | `32 B` | Sampel `2 Hz` (`stride = 30` tick): `tick`, waktu lomba, cuaca, `drying_line_progress`, suhu aspal, bendera. |
| **`CompactCarState`** | `56 B` | Kelipatan 4-byte bersih (11x `f32` = `44 B`, 3x `u16` = `6 B`, 6x `u8` = `6 B`; total `1.120 B`/frame untuk 20 mobil). |
| **`SparseImpactEntry`** | `88 B` | `frame_idx: u16` + `car_id: u8` + `_pad: u8` + byte mentah `ImpactTelemetry` (`84 B`). |
| **`EventRecordHeader`** | `16 B` + `align8` | Diikuti payload eksak `60 Hz` *sim-core* rata 8-byte (`(len + 7) & !7`): `DamageEvent` (`80 B`), `TrackHazard` (`52 B`), `TeamRadioTrigger` (`40 B`), `MarshalTask` (`36 B`), `SemanticMilestone` (`24 B`), `PartRepair` (`4 B`). |

- **Penulisan Atomik & Keamanan Pembacaan:** `replay_writer.rs` menulis ke file sementara `.tmp` dengan *drop guard*, memanggil `sync_all()` (`fsync` file + direktori induk), lalu melakukan *atomic* `rename`. `srr_reader.py` membaca lewat `mmap` *zero-copy* dengan batas dekompresi keras (`4 MiB` metadata, `32 MiB` per *chunk*) dan verifikasi `CRC32` menyeluruh.

- **Indeks kolumnar global (`harvest_index.parquet`)**: menyimpan pointer *seek* O(1) ke setiap chunk `60 s`, 7 sumbu *Coverage Matrix*, indeks *Team Radio*, serta skor drama *lookahead* `4 s`.
- **Pola konsumsi *zero-copy* Sprint 5**: ketiga konsumen membaca `harvest_index.parquet` terlebih dahulu, lalu men-seek langsung byte range chunk `60 s` yang relevan tanpa memuat penuh seluruh arsip ke memori:
  1. **`AI TV Director`**: mengambil rentang *lookahead* `4 s` dan metrik drama untuk melatih MLP `[128, 128]`.
  2. **`Duo Komentator` (LoRA `id`/`en`)**: mengambil *event* `60 Hz` dan metadata *self-contained* anti-halusinasi untuk menyusun pasangan dialog bilingual tergrounding.
  3. **`AI Team Radio` (khusus `player_team_id`)**: menyaring `TeamRadioTrigger` dan status strategi/kerusakan hanya untuk tim pemain.

### 10.6 Broadcast ML & Sinkronisasi Bundel Final (Sprint 5 & 6)

- **Dataset Tanpa Batas Atas Statis**: *Exhaustive Combinatorial State-Space Coverage* (~185k–260k sel skenario valid pasca-pruning) menggabungkan *Organic Replay Harvest* (arsip `.srr` + `harvest_index.parquet`), *Coverage Matrix Tracker*, dan *Combinatorial Counterfactual Synthesizer* (`py-bridge`) yang diverifikasi oleh `grounding_verifier.py`.
- **Bundel Final `SuperRace.app/Contents/Resources/assets/` (Sprint 6)**: `driver_policy.json`, `surrogate_model.json`, `strategist_policy.json`, `model_manifest.json`, `tv_director.json`, model GGUF komentator (`0.5B–1.5B` LoRA `id`/`en`), model ONNX TTS `id`/`en` (Piper/Kokoro), 8 berkas `.glb` + `asset_manifest.json` (SHA-256), serta `assets/locales/{id,en}.json`.
