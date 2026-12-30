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

## Sprint 3 — Bevy 3D PBR Client, On-View Rendering, Crash Visuals, Settings/i18n & Blender CLI

- **Cakupan**:
  - **Kontrak Telemetri Tabrakan Zero-Heap** (`crates/sim-core/src/telemetry/crash.rs`, `#[repr(C)] Copy`, ~6,8 KB): `FixedBuf<T, N>`, `ImpactTelemetry` (20 mobil), `DamageEvent` (16/tick), `PartRepairEvent` (8/tick), `TrackHazard` (64 aktif), `MarshalTask` (16 aktif), `CrashTelemetrySnapshot`, pola *Double-Buffer In-Place* (`SimFrameBridge`), serta *basic collision hook*.
  - **Trackmania PBR di `crates/super-race-client`** (target 60 FPS macOS Metal, `render_scale 0.80`, di bawah 250 *draw calls*): *Dynamic Asphalt* via `MaterialExtension<StandardMaterial>` (vertex color `Color` RGBA: `R` *racing/drying line*, `G` *puddle basin*, `B` *edge wear*, `A` *macro variation*), *Dual-Cubemap IBL* (tanpa SSR berat), `Tonemapping::AcesFitted`, `Bloom::NATURAL` (`prefilter.threshold = 1.25`), 3 *shadow cascades*, *contact shadow quad*, serta buffer tunggal pra-alokasi untuk *Rain Spray* (1.600 *quad* + *proximity fade*), *Skidmarks* (4.000 *ring buffer*), *Glowing Brake Discs* HDR, dan *Floor Sparks*.
  - **On-View Rendering & Tiered Draw Distance**: pemisahan data-visual (`VisualHistoryStore`: 4.000 *skidmark* + 512 `DebrisRecord` + `sector_index` per *chunk* 200 m), suspend CPU+GPU di luar POV (tetap di VRAM untuk *hard cut* instan), rasio *draw distance* bertingkat (`Near 250 m / Mid 450 m / Far 700 m`; Props/Debris/Crowd `0.45×`, Env `0.75×`, Mobil/Aspal `1.00×`), `DistanceFog` linear (`65%–98%`), dan `DepthOfField` mode `Gaussian`.
  - **4 Mode Kamera (Single-Camera Virtual Rig)**: `Broadcast` (`TracksidePan`, `Helicopter`, `OnboardTCam`, `NoseCam` + `HeuristicDirectorStub`), `3rd Person Wide`, `3rd Person Mid`, dan `1st Person Kokpit` (pegas *2nd-order* G-force 3 sumbu + *hard clamp* kokpit, *look-to-apex*, transparansi opsional `HALO_CenterPillar`, histeresis `DRIVER_Head`), dengan transisi *Local-Space Quintic Smootherstep* (`0.38 s`) antar POV mobil sama dan *Hard Cut* untuk sudut jauh.
  - **Efek Tabrakan Ala BeamNG & Visual Track Marshal**: *blendshape* deformasi, kemiringan *camber/toe*, *puncture wobble*, asap *coolant/oil*, geseran *Tecpro*, *Lightweight 6-DoF Debris Solver* + PBD *FIA Wheel Tether* (`1.05 m`), *Two-Speed Settlement* (*In-View* 60 Hz vs *Off-View* `fast_forward_settle`), *3-Layer Impact SFX*, dan karakter 3D *Track Marshal* (4 klip animasi + `carrying_slot`).
  - **Home Screen, Settings & i18n Anti-Hardcode**: persistensi atomik `~/Library/Application Support/SuperRace/settings.json` (`Graphics`, `Sounds`, `Language`, batas 64 KB, sanitasi `is_finite`, pemulihan korup, penerapan real-time 1 *frame* via `SettingsApplied`), kamus `assets/locales/{id,en}.json`, komponen `LocalizedText { key, args }` tanpa *hardcode string*, dan uji paritas 100% kunci + *placeholder*.
  - **Blender CLI Pipeline (`assets_pipeline/`)**: orkestrator `build_all_assets.py` (Blender `--background --factory-startup`) untuk 8 kategori `.glb` (`track_monza`, `car_f1_modular` + 10 *livery* dari `roster.json`, `driver_f1` + `MARSHAL_Rig`, `podium_gp`, `trophy_gp`, `crowd_pack` GPU instanced, `props_race_pack`, `pit_and_debris`) + `qa_validator.py` dan `asset_manifest.json` (SHA-256).
- **Definition of Done**:
  - `CrashTelemetrySnapshot` terbukti *zero-heap* (`#[repr(C)] Copy`, ~6,8 KB), bebas alokasi di hot loop, dan terhubung ke klien melalui `SimFrameBridge` (*Double-Buffer In-Place*).
  - `cargo run --release -p super-race-client` menjalankan 20 mobil RL di Monza pada 60 FPS macOS Metal (`render_scale 0.80`, di bawah 250 *draw calls*) dengan *Dynamic Asphalt*, *Dual-Cubemap IBL*, *On-View Rendering*, *tiered draw distance*, `DistanceFog` linear, `DepthOfField` `Gaussian`, dan 4 mode kamera aktif.
  - Efek tabrakan ala BeamNG (*blendshape*, *camber/toe*, *puncture wobble*, *6-DoF debris* + *wheel tether* `1.05 m`, *Two-Speed Settlement*, *3-Layer Impact SFX*) dan karakter 3D *Track Marshal* (4 klip animasi + `carrying_slot`) terverifikasi tanpa stutter.
  - Persistensi atomik `settings.json` (batas 64 KB, sanitasi `is_finite`, pemulihan korup, `SettingsApplied` 1 *frame*) dan uji paritas 100% kunci + *placeholder* `assets/locales/{id,en}.json` lulus tanpa *hardcode string*.
  - Seluruh 8 `.glb` lolos `qa_validator.py`, tercatat di `asset_manifest.json` (SHA-256), dan resolver path aset terverifikasi via `SUPER_RACE_ASSETS_DIR`, mode bundle `.app/Contents/Resources/assets`, dan fallback `./assets`.

## Sprint 4 — Authoritative BeamNG-Style Crash Effects, `TrackHazard`, Multi-Circuit & Full F1 Rules

- **Cakupan**:
  - **Fisika Tabrakan Otoritatif di `sim-core`**: penyerapan energi (penurunan restitusi saat karbon patah), torsi titik kontak 3D, *wheel-to-wheel launch impulse*, dan *14-Zone Stress Propagation* (suspensi bengkok, *downforce* hilang asimetris, radiator/oli bocor, *slow puncture/blowout*, DNF *wheel tether*).
  - **Authoritative `TrackHazard` & Marshal FSM**: `TrackHazard` (*it affects others*: *puncture* dari `SharpCarbonField`, kerusakan sekunder + *secondary deflection* dari `DetachedWingOrBody`), *Race Control Marshal FSM* (`Local Yellow` → `VSC` → `Safety Car` → `Red Flag`), plus 4 fitur observasi *hazard* & status kerusakan mobil untuk AI.
  - **Multi-Circuit, Regulasi F1 Penuh, Safety Shield & UI**: kalender 6–8 sirkuit F1 berkarakter kontras, `ProceduralTrackGenerator` ber-seed di `sim-core`, regulasi F1 penuh (`Practice`, `Q1–Q3`, `VSC/SC`, `Red/Blue Flag`, *pit stop* ganti hidung, Track Limits, kewajiban 2 kompon kering yang gugur otomatis di trek basah, 10 `PitBox` dengan *double-stack*, skala poin jarak terpotong Red Flag), **Deterministic Safety & Rule Shield** di Rust, serta UI penuh Quick Race & Career Mode (100% `LocalizedText`).
- **Definition of Done**:
  - Integration test deterministik di `sim-core` memverifikasi penyerapan energi, torsi kontak 3D, *14-Zone Stress Propagation*, efek sekunder `TrackHazard`, dan transisi *Race Control Marshal FSM*.
  - Seluruh regulasi F1 (`Practice`, `Q1–Q3`, `VSC/SC`, `Red/Blue Flag`, *pit stop* ganti hidung, Track Limits, kewajiban 2 kompon kering, *double-stack*, skala poin `<25%`, `25–50%`, `50–75%`, `>=75%`) dan **Deterministic Safety & Rule Shield** lulus uji deterministik.
  - `ProceduralTrackGenerator` menghasilkan 6–8 sirkuit valid tanpa overlap grid/pit box, dan seluruh UI Quick Race serta Career Mode menggunakan `LocalizedText` tanpa *hardcode string*.

## Sprint 4.5 — Master AI Training (Dual Co-Evolution Unbounded Mastery Loop)

### 4.5.1 Topologi Modul & Konfigurasi Tunggal (`ml/master_training/config.yaml`)

- **Konfigurasi terpusat**: Kunci seluruh parameter orkestrasi, kurikulum, reward, ambang gerbang sertifikasi, dan backend eksekusi di `ml/master_training/config.yaml` (`schema_version = 1`).
- **9 modul terkendali**: `orchestrator.py`, `checkpoint_store.py`, `racer_trainer.py`, `strategist_trainer.py`, `certification_gate.py`, `kaggle_offload.py`, `export_models.py`, `verify_parity.py`, dan `harvest_replays.py`.
- **Isolasi artefak**: Pisahkan secara tegas ruang eksperimen non-Git (`runs/sprint4_5/`, terdaftar di `.gitignore`) dari bobot produksi tersertifikasi (`assets/models/`).

### 4.5.2 Fungsi Reward AI Racer (60 Hz) & Kurikulum Fisika Penuh

- **6 komponen reward**:
  1. **Progres ternormalisasi**: hitung terhadap kecepatan referensi $v_{\text{ref}}$ dan `air_density_norm` ($\rho_{\text{rel}}$) dengan faktor skala `TacticalDirective`.
  2. ***Shaping* termal ban**: berikan reward menjaga jendela suhu optimal untuk seluruh 5 kompon ban.
  3. ***Racecraft* anti-*overtake farming***: batasi bonus menyalip dengan `cooldown 15 s` per pasangan lawan untuk mencegah osilasi posisi artifisial.
  4. **Penalti Intervensi Rule Shield Hibrida**: gabungkan bobot diskret per bit `ShieldedAction.active_flags` dengan penalti L2 jarak aksi mentah terhadap aksi keluaran Shield ($\lambda = 0.65$).
  5. **Penghindaran `TrackHazard`**: terapkan medan potensial penolak halus $\Phi_{\text{prox}}$ dalam jarak pandang reaktif, bonus lolos bersih `+0.35`, dan penalti kontak sekunder `-3.5/-6.0`.
  6. **Stabilitas & *Limp-Home* `Wounded Car`**: turunkan target kecepatan proporsional $\delta_{\text{dmg}}$, terapkan penalti *yaw*/osilasi kemudi, dan berikan bonus pulang ke pit `+2.50`.
- **Kurikulum fisika penuh**: latih pada seluruh **24 sirkuit F1** ditambah rasio `30%` sirkuit dari `ProceduralTrackGenerator`, dengan injeksi skenario *Wounded Car* (`22%`: sayap hilang, suspensi bengkok, *slow puncture*, bocor radiator di Mexico) serta injeksi `TrackHazard` (`28%`).

### 4.5.3 Dual Co-Evolution ("What to Take & What to Don't")

- **AI Racer (`racer_trainer.py`)**:
  - Terapkan *State-Masked Golden Anchor* ($\beta_0 = 0.08$, *cosine ramp* `60 m`, *unfreeze* lokal `3.5 s`) agar sektor *golden* tidak mengalami regresi saat memperbaiki sektor bermasalah.
  - Jalankan **Cross-Sector Boundary Re-Projection**: deteksi margin lingkaran gesek batas $\mu_{\text{phys}} < 0$ atau `local_stall_gens >= 2`, lalu lakukan *Golden Eviction* pada ekor Sektor $k-1$ sepanjang `4.5 s` dan *targeted reset* `7.0 s` di hulu titik gagal.
  - Gabungkan kandidat via *Multi-Candidate Policy Distillation* dari 3 cabang spesialis (`wet_and_wounded`, `street_and_hazard`, `high_speed_thin_air_pack`).
- **AI Strategist (`strategist_trainer.py`)**:
  - Jalankan *Auto-Refit Stint Surrogate* (target MAE `< 0.15 s/lap`) setiap kali `driver_champion` dipromosikan.
  - Jalankan **Cross-Stint Re-Projection**: evaluasi *local stint feasibility check* terhadap *eviction* Stint $k-1$ dari `Regime-Masked Golden Strategy Archive`, lakukan *joint beam search* terverifikasi `sim-core`, dan pelihara `Strategic Hard-Negative Pool` berkapasitas `16.384` entri.
  - Kunci target `0%` *strategic dumb mistakes* pada `Hard` untuk 5 kategori (*late rain crossover*, *tyre cliff*, *pre-rain dry pit trap*, *unnecessary double-stack*, *irrational nose change*).
  - Kalibrasi `Medium` (`tau 0.45`, lag `1 lap`) dan `Easy` (`tau 1.10`, lag `2 lap`) di atas bobot `Hard` matang serta validasi seluruh rencana lewat `LegalStrategyValidator`.

### 4.5.4 Checkpoint Champion Atomik, Hard Discard Rollback & Dual Execution Backend

- **Struktur checkpoint & Atomic Swap**: simpan state tersertifikasi di `runs/sprint4_5/champion/` (`master_state.json` ber-SHA-256 + 6 artefak inti). Jalankan promosi dari *sandbox* `staging/gen_G/` melalui **Atomic Swap** (`champion_next/` → `fsync` → backup `champion_prev/` → `rename`).
- **Hard Discard Rollback**: setiap regresi pada sel *golden* langsung memicu *early-abort*, mencatat penyebab ke `telemetry/discarded.jsonl`, menghapus total `staging/gen_G/`, dan menaikkan `local_stall_gens` tanpa menyentuh `champion/`.
- **Mode Lokal (`Chunked Auto-Resume` MacBook Pro)**: jalankan dengan `--chunk-minutes 45` (margin aman `3 menit`), `--max-threads 6`, penanganan `SIGINT`/`SIGTERM` untuk *graceful flush*, dan *thermal cooldown* `20 s` antar *chunk*.
- **Mode Offload GPU (`Kaggle CLI Auto-Chaining`)**: `kaggle_offload.py` membundel state dan kode Rust, meng-*cache* wheel Linux `py-bridge` berkunci SHA-256 sumber Rust (`wheel_cache/`), menjaga batas *wall-clock* `480 menit`, memverifikasi SHA-256 seluruh berkas unduhan, dan menjalankan `--auto-chain` hingga `certified == true`.

### 4.5.5 Gerbang Sertifikasi Mutlak (`certification_gate.py`) & Verifikasi Paritas

- **Evaluasi penuh**: jalankan `while not certified` melintasi **24 sirkuit F1 + 20 sirkuit prosedural *unseen*** selama **3 batch *seed* acak beruntun** dengan 5 pilar gerbang keras:
  1. Kepatuhan berkendara & regulasi: `0%` *solo dumb*, `0%` *hard rule violations*.
  2. Stabilitas start & *pack*: `0%` *Turn 1 deadlock*.
  3. Ketangguhan mobil rusak: `100%` *wounded limp-home pit*.
  4. Penghindaran bahaya lintasan: `>= 99.5%` *hazard avoidance*.
  5. Kualitas strategi & monotonisitas tingkat kesulitan: `0%` *Hard strategic dumb*, `Hard > Medium > Easy`.
- **Umpan balik re-proyeksi**: terbitkan `failure_records[]` terstruktur sebagai masukan langsung ke siklus re-proyeksi berikutnya hingga seluruh pilar lulus tanpa pengecualian.
- **Ekspor atomik & Verifikasi Paritas PyTorch–Rust**: ekspor ke `assets/models/{driver_policy,surrogate_model,strategist_policy,model_manifest}.json` melalui `export_models.py`, lalu verifikasi dengan `verify_parity.py` (512 vektor) dan `cargo test --release -p sim-core --test model_parity` (`max_abs_diff < 1e-4`, `0` NaN/Inf, `0` alokasi *heap*, dan inferensi 20 mobil + Strategist `< 0.70 ms/step`).

### 4.5.6 Panen Arsip Replay Terkompresi `.srr` untuk Sprint 5 (`harvest_replays.py`)

- **Panen otomatis pasca-sertifikasi**: hasilkan `150` balapan/sirkuit × `24` GP (`3.600` balapan, estimasi `~7–9 GB`) dalam format biner **`.srr` (Super Race Replay v1)** *Dual-Rate Chunked 60 s*:
  - Laju dasar `2 Hz`: `DenseState2Hz`.
  - Laju penuh `60 Hz` *lossless*: `DamageEvent`, `PartRepairEvent`, `TrackHazard`, `MarshalTask`, `TeamRadioTrigger`, `SemanticMilestone`.
  - Kompresi `zstd` level 6 dengan blok metadata *self-contained* anti-halusinasi dan footer *seek table* + `CRC32`.
- **Indeks kolumnar global**: bangun **`harvest_index.parquet`** berisi pointer *seek* O(1), 7 sumbu *Coverage Matrix*, indeks *Team Radio*, dan skor drama *lookahead* 4 s untuk dikonsumsi langsung oleh pipeline Sprint 5 (`AI TV Director`, `Duo Komentator LoRA`, dan `AI Team Radio` khusus `player_team_id`).

- **Definition of Done**:
  - `certification_gate.py` mencatat kelulusan seluruh 5 pilar gerbang keras (`0%` *solo dumb*, `0%` *hard rule violations*, `0%` *Turn 1 deadlock*, `100%` *wounded limp-home pit*, `>= 99.5%` *hazard avoidance*, `0%` *Hard strategic dumb*, `Hard > Medium > Easy`) pada 24 sirkuit F1 + 20 sirkuit prosedural *unseen* selama 3 batch *seed* acak beruntun.
  - Ekspor atomik `assets/models/{driver_policy,surrogate_model,strategist_policy,model_manifest}.json` lulus 100% `LegalStrategyValidator`, `verify_parity.py` (512 vektor), dan `cargo test --release -p sim-core --test model_parity` (`max_abs_diff < 1e-4`, `0` NaN/Inf, `0` alokasi *heap*, dan inferensi 20 mobil + Strategist `< 0.70 ms/step`).
  - Panen 3.600 arsip `.srr` beserta `harvest_index.parquet` lulus verifikasi integritas `CRC32` dan validasi pointer *seek* O(1) di seluruh 24 GP.

## Sprint 5 — Broadcast ML (Exhaustive Combinatorial Dataset), AI TV Director & Duo Komentator AI

- **Antarmuka Konsumsi Arsip `.srr` (dari Sprint 4.5)**: Seluruh konsumen Sprint 5 (`AI TV Director`, `Duo Komentator LoRA`, dan `AI Team Radio` khusus `player_team_id`) membaca langsung indeks kolumnar `harvest_index.parquet` dan men-seek blok `60 s` pada arsip `.srr` (`3.600` balapan) secara *zero-copy* berbekal blok metadata *self-contained* anti-halusinasi.
- **Cakupan**:
  - **`Semantic Physics Event Feed`**: implementasi `broadcast/event_feed.rs` berisi 18 `PhysicsEventKind` prioritas 1–4, *coalescing* `0.45 s`, dan *Hybrid Hype Classifier*.
  - **Exhaustive Combinatorial Dataset**: dataset **tanpa batas atas statis** berbasis *Exhaustive Combinatorial State-Space Coverage* (~185k–260k sel skenario valid pasca-pruning) melalui *Organic Replay Harvest* Sprint 4.5 + *Coverage Matrix Tracker* + *Combinatorial Counterfactual Synthesizer* (`py-bridge`) + `grounding_verifier.py` untuk menghasilkan 200k–400k+ pasangan JSONL bilingual (`id`/`en`) dan 12M–30M+ langkah *lookahead* TV Director.
  - **Predictive Lookahead AI TV Director & Duo Komentator AI**: AI TV Director berbasis MLP `[128, 128]` Rust (jendela *lookahead* 4 detik, kesesuaian sudut kamera, *Comms Sync*, *anti-whiplash* 3 s, *anti-sector-thrashing*) menggantikan `HeuristicDirectorStub` pada `CameraRig.director_cmd`; Duo Komentator AI (`0.5B–1.5B` LoRA `id`/`en` GGUF + Piper/Kokoro ONNX TTS sinkron `UserSettings`) di background worker + audio playback worker lock-free, serta HUD telemetri F1 minimalis tanpa clutter (100% `LocalizedText`).
- **Definition of Done**:
  - `grounding_verifier.py` dan *Coverage Matrix Tracker* memvalidasi cakupan sel skenario valid (200k–400k+ pasangan JSONL bilingual `id`/`en`, 12M–30M+ langkah *lookahead* TV Director) tanpa pelanggaran fakta fisika.
  - AI TV Director lolos metrik *anti-whiplash* 3 s, *anti-sector-thrashing*, kesesuaian sudut kamera, dan *Comms Sync* saat memproses replay uji dan balapan live.
  - Duo Komentator AI (`id`/`en`) sinkron `UserSettings` tanpa menjatuhkan Bevy main thread di bawah 60 FPS; HUD menampilkan seluruh status regulasi, interval, ban, dan penalti secara bersih bebas emoji dekoratif atau *hardcode string*.

## Sprint 6 — Ekspansi Sirkuit, Podium/Driver Rig, QA End-to-End & Packaging macOS

- **Cakupan**: Ekspansi pipeline 4 lapis untuk **Red Bull Ring** dan **Suzuka**, penyelesaian driver hybrid rig (IK kokpit + full humanoid podium), piala dan emitter partikel sampanye, penonton GPU instanced dengan vertex shader sorak-sorai, optimasi memori/frame-time, uji soak end-to-end 1 musim penuh, serta packaging distribusi `SuperRace.app` (`cargo-bundle`) dan `SuperRace.dmg` (`hdiutil` atau `create-dmg`).
- **Catatan Sinkronisasi Bundling macOS**: Seluruh artefak final berikut wajib ikut dibundel ke dalam `SuperRace.app/Contents/Resources/assets/`:
  - `driver_policy.json`
  - `surrogate_model.json`
  - `strategist_policy.json`
  - `tv_director.json`
  - Model GGUF komentator (`0.5B–1.5B` LoRA `id`/`en`)
  - Model ONNX TTS `id`/`en` (Piper/Kokoro)
  - 8 berkas `.glb` (`track_monza`, `car_f1_modular`, `driver_f1`, `podium_gp`, `trophy_gp`, `crowd_pack`, `props_race_pack`, `pit_and_debris`) + `asset_manifest.json` (SHA-256)
  - `assets/locales/{id,en}.json`
- **Definition of Done**:
  - Seluruh sirkuit kalender (minimal Monza, Red Bull Ring, Suzuka, hingga ekspansi Sprint 4) dapat dimainkan penuh dari Qualifying hingga selebrasi Podium tanpa error aset atau crash.
  - Seluruh bobot model AI, berkas lokalisasi, 8 `.glb`, dan `asset_manifest.json` termuat bersih serta lulus verifikasi checksum SHA-256 dari dalam `SuperRace.app/Contents/Resources/assets` di direktori terisolasi di luar workspace.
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
