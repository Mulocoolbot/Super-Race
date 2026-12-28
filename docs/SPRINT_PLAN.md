# Peta Jalan Pengembangan — Super Race (Sprint 0–6)

Dokumen ini mengunci urutan eksekusi, batas deliverable, Definition of Done (DoD), serta format serah terima standar untuk seluruh fase pengembangan Super Race.

## Sprint 0 — Workspace, Skills, Rules, Tooling Check & Dokumen Desain Master

- **Cakupan**: Inisialisasi dan verifikasi remote Git, instalasi koleksi skill ke `.agent/skills/` tanpa `.git` bersarang, penyusunan `.agent/rules/super-race.md`, `.gitignore`, skrip cek tooling macOS `scripts/check_env.sh`, serta tiga dokumen desain master (`docs/SPEC.md`, `docs/ARCHITECTURE.md`, `docs/SPRINT_PLAN.md`).
- **Batasan**: Tanpa `Cargo.toml`, kode Rust, skrip ML Python, maupun aset 3D.
- **Definition of Done**:
  - `git remote -v` mengarah ke `https://github.com/Mulocoolbot/Super-Race.git`.
  - `.agent/skills/` berisi koleksi skill lengkap dan `find .agent/skills -name ".git"` tidak menghasilkan output.
  - Seluruh file aturan, `.gitignore`, skrip cek env, dan 3 dokumen desain lengkap, tidak kosong, bebas placeholder, dan lolos verifikasi.
  - `bash scripts/check_env.sh` mengembalikan exit code `0` dengan status `git`, `rustc`, dan `cargo` terdeteksi `OK`.

## Sprint 1 — Pondasi Cargo Workspace & Headless Simulation Core (`crates/sim-core`)

- **Cakupan**: Pembentukan Cargo workspace di root monorepo, pembuatan `crates/sim-core` murni tanpa dependensi grafis, representasi data Sirkuit Monza (centerline, sektor 1–3, DRS detection/activation, pit lane, 6 surface zone), fisika kendaraan F1 fixed-timestep 60 Hz (sub-stepping 240 Hz), model 5 kompon ban, cuaca dinamis dasar, serta pemisahan kontrak `TelemetryFrame` dan `CarObservation`.
- **Definition of Done**:
  - `cargo test -p sim-core` lulus 100%, termasuk test determinisme bit-exact dari seed `ChaCha8Rng` yang sama.
  - `cargo tree -p sim-core` bebas dari dependensi Bevy, `wgpu`, `winit`, atau library grafis lainnya.
  - Test invariansi membuktikan `CarObservation` bebas dari koordinat absolut `world_pos_xyz` dan `world_yaw_rad` milik `TelemetryFrame`.
  - Test harness internal di `tests/` mampu menjalankan seluruh grid mobil mengelilingi Monza dengan kecepatan dan konsumsi ban fisik realistis serta benchmark loop simulasi jauh di bawah anggaran 1 ms per tick (baseline Sprint 1 kemudian diperluas ke 20 mobil pada Sprint 1.5).

## Sprint 1.5 — Ekspansi Grid ke 20 Mobil / 10 Tim F1 Resmi

- **Cakupan**: Sinkronisasi seluruh dokumen desain dan aturan proyek ke spesifikasi 20 mobil / 10 tim resmi (2 mobil per tim dengan `car_number` unik dan warna kamera T-Cam Hitam/Kuning Stabilo), pembaruan geometri `assets/tracks/monza.json` dengan 20 slot *starting grid* dan 10 `pit_boxes` terdistribusi merata, refactor konstanta terpusat (`NUM_CARS = 20`, `NUM_TEAMS = 10`, `CARS_PER_TEAM = 2`), model `PitBox` dan penanda kesiapan *double-stack*, aturan `blue_flag_active` untuk *backmarker*, serta ekspansi seluruh test ke 20 mobil dan 190 pasangan tabrakan unik.
- **Definition of Done**:
  - Seluruh dokumen di `docs/` dan `.agent/rules/super-race.md` konsisten dengan 20 mobil / 10 tim / 10 livery / Q1 (`20 -> 15`) - Q2 (`15 -> 10`) - Q3 (`10 -> Pole`).
  - `assets/tracks/monza.json` lolos validator ketat dengan 20 slot grid bebas *overlap* dan 10 pit box di dalam segmen pit lane.
  - `cargo test --workspace` lulus 100% dengan 20 mobil aktif tanpa dependensi Bevy/grafis/PyO3 pada `sim-core`.

## Sprint 1.6 — Roster Resmi, Fisika Termal/Iklim, Cuaca Dinamis & Kontrak Strategi

- **Cakupan**: Penambahan *single source of truth* `assets/roster.json` (10 tim, 20 pembalap, 6 arketipe 5D, konvensi T-Cam `#111111`/`#E8FF00`, `#17` dipensiunkan) beserta `RosterManager` dan `PlayerCharacterOverride` dengan resolusi bentrok nomor deterministik; perluasan `assets/tracks/monza.json` dan `track/` dengan `ClimateProfile` kalender F1 September Monza; upgrade fisika termal 5 kompon ban (*cold graining*, *overheat blistering*, *water cooling* vs *drying line*); dynamic weather probabilistik proporsional `LapPreset` (`5/7/10/15/Full`) + override `QuickRace` + `WeatherRadar` 5 lap; kontrak strategi (`GameMode`, `Difficulty`, `PreRaceStrategy`, `TacticalDirective`, `SessionConfig`, `compute_effective_style_vec`, baseline `generate_ai_strategies`); serta perluasan final `CarObservation` (`OBS_DIM = 31`) dan `TelemetryFrame`.
- **Definition of Done**:
  - `assets/roster.json` dan `assets/tracks/monza.json` lulus validator ketat tanpa `panic!`.
  - Seluruh tes termal ban, skala `LapPreset`, override cuaca, `WeatherRadar`, `compute_effective_style_vec`, dan `OBS_DIM = 31` lulus 100% di `cargo test --workspace`.
  - `sim-core` tetap bebas dependensi Bevy/grafis/PyO3 dan 0 alokasi di hot loop.

## Sprint 2 — PyO3 Bridge (`crates/py-bridge`), Pelatihan 20 Pembalap RL & AI Pre-Race Strategist

- **Cakupan**: Implementasi `crates/py-bridge` via PyO3 + Maturin, lingkungan Gymnasium multi-agent di `ml/` yang mengonsumsi `CarObservation` relatif (`OBS_DIM = 31`), pelatihan PPO/SAC dengan strategi **policy sharing** dan pengacakan penuh pada `effective_style_vec` 5D serta variasi suhu/cuaca untuk seluruh 20 pembalap F1, pengembangan **AI Pre-Race Strategist & Race Engineer** untuk level `Easy`, `Medium`, dan `Hard`, ekspor bobot kebijakan ringan, serta engine inferensi forward-pass Rust murni di dalam `sim-core`.
- **Definition of Done**:
  - `maturin develop` berhasil dan uji paritas membuktikan transisi state via `py-bridge` 100% identik dengan eksekusi native `sim-core`.
  - Kebijakan 20 pembalap RL mampu menyelesaikan lap Monza bersih dalam kondisi kering dan basah tanpa keluar lintasan berulang.
  - Inferensi Rust murni untuk seluruh 20 mobil terukur `< 1 ms/frame` pada mode `--release`.
  - Laporan hasil pelatihan (kurva reward, waktu lap rata-rata, variasi arketipe pembalap) tersimpan tanpa memasukkan checkpoint mentah besar ke Git.

## Sprint 3 — Blender CLI Asset Pipeline (`assets_pipeline/`) & Klien 3D Bevy Trackmania (Monza)

- **Cakupan**: Pembuatan skrip otomasi Blender CLI (`bpy`) untuk Sirkuit Monza 4 lapis (DEM, OSM, hero landmarks, instancing/LOD) serta aset mobil F1 modular breakable dengan **10 tekstur livery tim** dari `assets/roster.json` (lebih hemat VRAM dibanding livery individu per mobil) dikombinasikan dengan `car_number` dan warna T-Cam (`#111111` / `#E8FF00`), budget poligon LOD0 ketat **20.000–30.000 tris per mobil**, **4 mode kamera pemain** (`Broadcast / Cinematic`, `3rd Person Wide POV`, `3rd Person Mid POV`, `1st Person POV`), starting lights, LED marshal, dan pembatas lintasan sesuai konvensi node `.glb`. Implementasi `crates/super-race-client` berbasis Bevy ECS + Avian3D/Rapier3D (visual destruction), resolver path aset macOS `current_exe()`, efek spray hujan, dan drying line visual.
- **Definition of Done**:
  - Seluruh `.glb` hasil ekspor lolos pemeriksaan nama node wajib (`WHEEL_FL`, `WHEEL_FR`, `WHEEL_RL`, `WHEEL_RR`, `BREAKABLE_Wing_Front`, `BREAKABLE_Wing_Rear`, `DRS_Flap`, `COLLIDER_Barrier`, `LIGHT_Start_01..05`, `LED_Marshal_Sector1..3`).
  - `cargo run --release -p super-race-client` menampilkan balapan 20 mobil RL di Monza pada target 60 FPS (LOD0 20.000–30.000 tris/mobil) dengan animasi roda, steering, bukaan DRS, dan sayap lepas rigid-body saat tabrakan.
  - Resolver path aset terverifikasi bekerja lewat `SUPER_RACE_ASSETS_DIR`, mode bundle `.app/Contents/Resources/assets`, dan fallback `./assets`.

## Sprint 4 — Regulasi Race Control Penuh & Race Engineer AI

- **Cakupan**: Penyelesaian seluruh alur akhir pekan F1: Practice (opsional / fast-forward), Qualifying resmi F1 Q1 (`20 -> 15`, gugur 5), Q2 (`15 -> 10`, gugur 5), Q3 (`10 -> Pole`, termasuk opsi *broadcast* 1-by-1 shootout), kewajiban 2 kompon kering (gugur otomatis di trek basah), Track Limits lengkap (peringatan -> hitam-putih ke-3 -> penalti `+5 detik` ke-4+), Local Yellow, Blue Flag (*backmarker* `<= 1.2 detik`), VSC delta, Safety Car fisik, 10 `PitBox` dengan *double-stack pit stop*, Red Flag (pit repair/ganti ban + restart + skala poin jarak terpotong), serta implementasi model keputusan Race Engineer AI berbasis prakiraan cuaca probabilistik 3–5 lap.
- **Definition of Done**:
  - Seluruh skenario regulasi Race Control terverifikasi melalui integration test otomatis deterministik di `sim-core`.
  - Race Engineer AI mampu memicu strategi pit stop berbeda (undercut/overcut dan peralihan `Soft`/`Medium`/`Hard`/`Intermediate`/`FullWet`) ketika simulasi cuaca bertransisi dari kering ke hujan maupun kembali kering.
  - Klasemen pembalap dan konstruktor terhitung tepat untuk skenario balapan penuh maupun Red Flag terpotong (`<25%`, `25–50%`, `50–75%`, `>=75%`).

## Sprint 5 — AI TV Director, Duo Komentator AI, Audio Worker & HUD Telemetri F1

- **Cakupan**: Pelatihan AI TV Director dari replay telemetri dengan predictive lookahead reward 3–5 detik dan penalti anti-jitter, integrasi kamera otomatis di `super-race-client`, pipeline Duo Komentator AI (fine-tuned SLM 0.5B–1.5B LoRA + Hype & Interruption Classifier + Piper/Kokoro ONNX TTS) di background thread + audio playback worker lock-free, HUD telemetri F1 minimalis tanpa clutter (tower timing live, badge bendera, radar cuaca, telemetri ban/DRS), serta **UI menu Quick Race, Career Mode, Character Editor, Pre-Race Strategy Menu bergaya MotoGP, dan *save state* musim**.
- **Definition of Done**:
  - AI TV Director tidak menghasilkan pergantian kamera osilatif (rasio cut per menit berada di batas nyaman siaran) dan menangkap kejadian overtake/insiden dari replay uji.
  - Duo Komentator AI menghasilkan dialog kontekstual dua persona dengan interupsi hype pada momen kritis tanpa menyebabkan drop frame di bawah 60 FPS pada Bevy main thread.
  - HUD menampilkan seluruh status regulasi, interval, kompon ban, dan penalti secara jelas dan bebas emoji dekoratif atau label redundan.

## Sprint 6 — Ekspansi Sirkuit, Podium/Driver Rig, QA End-to-End & Packaging macOS

- **Cakupan**: Ekspansi pipeline 4 lapis untuk **Red Bull Ring** dan **Suzuka**, penyelesaian driver hybrid rig (IK kokpit + full humanoid podium), piala dan emitter partikel sampanye, penonton GPU instanced dengan vertex shader sorak-sorai, optimasi memori/frame-time, uji soak end-to-end 1 musim penuh, serta packaging distribusi `SuperRace.app` (`cargo-bundle`) dan `SuperRace.dmg` (`hdiutil` atau `create-dmg`).
- **Definition of Done**:
  - Ketiga sirkuit (Monza, Red Bull Ring, Suzuka) dapat dimainkan penuh dari Qualifying hingga selebrasi Podium tanpa error aset atau crash.
  - Seluruh bobot model AI dan aset termuat bersih dari dalam `SuperRace.app/Contents/Resources/assets` di direktori terisolasi di luar workspace.
  - Berkas `.dmg` lolos verifikasi buka/jalankan pada macOS Apple Silicon dengan performa stabil dan laporan QA end-to-end lengkap.

## Template Baku Sprint Handoff Summary

Pada akhir setiap sprint (mulai Sprint 1 hingga Sprint 6), agen wajib mengisi ringkasan serah terima menggunakan struktur baku berikut agar panduan sprint berikutnya selalu selaras dengan kondisi kode aktual:

### 1. Daftar File & Modul Baru
- Sebutkan path relatif setiap file/modul yang dibuat atau diubah secara signifikan beserta tanggung jawab tunggalnya.

### 2. Public API & Struct Signatures
- Cantumkan struct, enum, trait, konstanta, dan fungsi publik baru beserta tipe parameter dan nilai kembaliannya (khususnya perubahan pada `TelemetryFrame` atau binding `py-bridge`).

### 3. Dimensi Observasi / Aksi & Kontrak Data
- Tuliskan dimensi vektor observasi RL, dimensi/rentang aksi, daftar fitur relatif yang aktif, skema format bobot model, atau perubahan field kontrak JSON/ONNX/`.glb` node.

### 4. Hasil Benchmark & Test
- Cantumkan perintah uji yang benar-benar dijalankan, jumlah test lulus/gagal, waktu eksekusi loop simulasi atau inferensi (ms/frame), serta metrik performa FPS/memori bila relevan.

### 5. Catatan Deviasi / Keputusan Arsitektur
- Catat setiap penyesuaian terhadap dokumen master beserta alasan teknis, dampak pada sprint berikutnya, dan mitigasi risiko yang diterapkan.
