# Super Race — Aturan Arsitektur & Perilaku Agen

Dokumen ini adalah kontrak aturan tertinggi untuk seluruh agen pengembang yang bekerja di repositori `Super-Race`.

## 1. Precedence Rule (Hard Override & Prioritas Aturan)

Aturan dalam `.agent/rules/super-race.md` bersifat **hard override** dan **selalu mengalahkan** instruksi umum, pola desain, contoh kode, atau konvensi dari skill mana pun di dalam `.agent/skills/`. Stack aktif repositori dikunci mutlak pada **Rust + Bevy + PyO3 + Python + Blender CLI**. Apabila terjadi konflik antara panduan skill eksternal dan dokumen ini, agen wajib mengikuti dokumen ini dan mengabaikan instruksi skill eksternal tersebut tanpa pengecualian.

## 2. Active Tech Stack (Monorepo)

Seluruh kode, aset, dan pipeline wajib mengikuti pembagian modul monorepo berikut:

- `crates/sim-core`: Mesin simulasi headless murni dalam Rust (fisika kendaraan F1, geometri dan zona permukaan lintasan, 5 kompon ban, cuaca dinamis, Race Control, ekstraktor observasi relatif, dan inferensi neural network forward-pass). **Wajib nol dependensi Bevy, `wgpu`, windowing, audio, atau pustaka grafis lainnya.**
- `crates/py-bridge`: Binding PyO3 + Maturin yang mengekspos `sim-core` ke Python dengan fisika 100% identik (single source of truth).
- `crates/super-race-client`: Aplikasi desktop 3D macOS native berbasis Bevy ECS + Avian3D/Rapier3D (khusus simulasi destruction visual rigid-body breakable parts), rendering PBR gaya Trackmania, audio worker thread, dan HUD telemetri F1.
- `ml/`: Ekosistem pelatihan dan ekspor model Python (Gymnasium, PyTorch, Stable-Baselines3 PPO/SAC, LoRA fine-tuning SLM 0.5B–1.5B, serta pipeline Piper/Kokoro ONNX TTS).
- `assets_pipeline/`: Otomasi Blender CLI (`blender --background --python ...`) menggunakan `bpy` untuk membangun sirkuit berbasis GIS/OSM dan 8 kategori aset `.glb` secara prosedural tanpa modeling manual.

## 3. Larangan Mutlak Engine Lain (Skill Denylist & Allowlist)

Seluruh logika gameplay dan rendering wajib ditulis menggunakan **Rust + Bevy ECS + PyO3 + Python + Blender CLI** sesuai batas modul. Agen **dilarang keras** menggunakan pola OOP, API, komponen, shader, istilah, atau arsitektur dari engine lain berikut:

- **Unity**: `MonoBehaviour`, `ScriptableObject`, prefab Unity, C#, HLSL Unity shader.
- **Unreal Engine**: `Actor`, `UObject`, `AActor`, Blueprint, UPROPERTY/UFUNCTION.
- **Godot**: `Node`, `SceneTree`, GDScript, `.tscn`, `.tres`.

### Skill Denylist (Dinonaktifkan / Dilarang Dimuat)

Meskipun tersedia secara lokal di `.agent/skills/`, direktori skill berikut **dinonaktifkan sepenuhnya** dan dilarang dirujuk sebagai dasar implementasi Super Race:

- `.agent/skills/unity/**` (9 skill Unity).
- `.agent/skills/unreal/**` (6 skill Unreal Engine).
- `.agent/skills/godot/**` (16 skill Godot).
- `.agent/skills/ebitengine/**`.
- `.agent/skills/web-engines/**`.
- `.agent/skills/other-engines/defold-core`, `.agent/skills/other-engines/love2d-core`, `.agent/skills/other-engines/pygame-core`, dan `.agent/skills/other-engines/roblox-*`.

### Skill Terbatas (Hanya Non-ML Scope)

- `.agent/skills/disciplines/ai-behavior-trees-utility-ai` dan `.agent/skills/disciplines/game-ai`: **dilarang** digunakan untuk keempat sistem ML wajib (20 Pembalap F1 RL, Race Engineer AI, AI TV Director, Duo Komentator AI). Pola klasik/waypoint hanya diizinkan untuk Safety Car, navigasi masuk/keluar kotak pit, dan test harness di dalam `tests/`.

### Skill Diizinkan (Tunduk pada Dokumen Ini)

- `.agent/skills/other-engines/bevy-ecs`.
- Skill lintas-engine netral di `.agent/skills/disciplines/**`, `.agent/skills/genres/**`, dan `.agent/skills/workflows/**` selain pengecualian di atas, selama tidak bertentangan dengan arsitektur Rust + Bevy + PyO3 + Python + Blender CLI.

## 4. Kebijakan Wajib Multi-Agent ML

Seluruh agen cerdas dalam produk akhir wajib berbasis pembelajaran mesin sesuai spesifikasi berikut:

1. **20 Pembalap F1 / 10 Tim Resmi (Deep RL — Policy Sharing)**:
   - Wajib dilatih menggunakan PPO atau SAC melalui `py-bridge` terhadap `sim-core` (grid 20 mobil, 10 tim, 2 pembalap per tim, dibedakan melalui `car_number` dan warna T-Cam Hitam/Kuning Stabilo).
   - Hanya boleh menerima **observasi relatif** (dilarang memasukkan koordinat absolut dunia `(x, y)` atau `(x, y, z)` maupun jarak `s` absolut mentah ke dalam vektor observasi).
   - Wajib dilatih dengan domain randomization cuaca (`Clear`, `Overcast`, `LightRain`, `HeavyRain`, serta variasi `track_wetness`).
   - Wajib menerapkan strategi *policy sharing* dengan **4–6 arketipe kepribadian** (*late-braker*, *tyre whisperer*, *wet specialist*, *defensive*, *aggressive overtaker*, *consistent metronome*) atau vektor parameter gaya balap sebagai input tambahan agar perilaku 20 pembalap beragam tanpa melatih 20 jaringan saraf terpisah dari nol.
   - Wajib dieksekusi di runtime Rust menggunakan inferensi forward-pass murni dengan anggaran latensi `< 1 ms/frame` untuk seluruh 20 mobil.
   - Aset 3D kendaraan menggunakan **10 tekstur livery tim** (dikombinasikan dengan nomor mobil dan warna T-Cam) dengan batas poligon LOD0 **20.000–30.000 tris per mobil** untuk menjaga kestabilan 60 FPS pada 20 mobil simultan.
2. **Race Engineer AI**:
   - Wajib berbasis model keputusan dan radar cuaca probabilistik 3–5 lap ke depan untuk menentukan waktu pit stop, undercut/overcut, dan pemilihan kompon ban.
3. **AI TV Director**:
   - Wajib dilatih dari replay telemetri dengan *predictive lookahead reward* 3–5 detik untuk mengantisipasi aksi overtake/insiden serta penalti *anti-jitter* agar perpindahan kamera tidak agresif atau berosilasi.
4. **Duo Komentator AI**:
   - Wajib menggunakan fine-tuned SLM 0.5B–1.5B dengan LoRA, dipadukan dengan *Hype & Interruption Classifier* dan sintesis suara Piper/Kokoro ONNX TTS yang berjalan asinkron di background dan audio worker thread (dilarang memblokir loop simulasi atau frame rendering).
5. **Batas Ketat Logika Jalur Klasik**:
   - Algoritma waypoint atau spline follower klasik **hanya diizinkan** untuk:
     - Safety Car fisik di lintasan.
     - Navigasi otomatis masuk dan keluar kotak pit (pit lane entry/exit).
     - Test harness internal di dalam direktori `tests/`.

## 5. Target Platform & Path Aset macOS

- Target distribusi utama adalah aplikasi desktop macOS native (`.app` via `cargo-bundle`, `.dmg` via `hdiutil`/`create-dmg`).
- Seluruh path aset 3D, data sirkuit, dan bobot model AI wajib dihitung relatif terhadap lokasi executable (`std::env::current_exe()`).
- Urutan resolusi wajib mendukung:
  1. Override variabel lingkungan `SUPER_RACE_ASSETS_DIR` (untuk pengujian headless/CI).
  2. Bundle macOS `<exe_dir>/../Resources/assets`.
  3. Fallback direktori workspace `./assets` atau `<workspace_root>/assets` saat pengembangan (`cargo run --release`).
- Dilarang melakukan hardcode path absolut lokal pengguna seperti `/Users/...`.

## 6. Konvensi Penamaan Node `.glb` (Blender -> Bevy)

Seluruh aset `.glb` hasil ekspor `assets_pipeline/` yang dikonsumsi `super-race-client` wajib mematuhi 16 nama node baku berikut secara persis (case-sensitive):

| Nama Node Baku | Fungsi di Bevy ECS |
| --- | --- |
| `WHEEL_FL` | Mesh dan pivot roda depan kiri (rotasi spin + steering). |
| `WHEEL_FR` | Mesh dan pivot roda depan kanan (rotasi spin + steering). |
| `WHEEL_RL` | Mesh dan pivot roda belakang kiri (rotasi spin). |
| `WHEEL_RR` | Mesh dan pivot roda belakang kanan (rotasi spin). |
| `BREAKABLE_Wing_Front` | Sayap depan yang terlepas menjadi rigid-body physics saat tabrakan. |
| `BREAKABLE_Wing_Rear` | Sayap belakang yang terlepas menjadi rigid-body physics saat tabrakan. |
| `DRS_Flap` | Elemen flap DRS belakang yang berotasi saat `drs_active == true`. |
| `COLLIDER_Barrier` | Geometri pembatas lintasan untuk deteksi tabrakan dan visual impact. |
| `LIGHT_Start_01` | Lampu merah start gantry #1 pada sekuens start. |
| `LIGHT_Start_02` | Lampu merah start gantry #2 pada sekuens start. |
| `LIGHT_Start_03` | Lampu merah start gantry #3 pada sekuens start. |
| `LIGHT_Start_04` | Lampu merah start gantry #4 pada sekuens start. |
| `LIGHT_Start_05` | Lampu merah start gantry #5 pada sekuens start. |
| `LED_Marshal_Sector1` | Panel LED marshal sektor 1 (hijau, kuning, merah, SC/VSC). |
| `LED_Marshal_Sector2` | Panel LED marshal sektor 2 (hijau, kuning, merah, SC/VSC). |
| `LED_Marshal_Sector3` | Panel LED marshal sektor 3 (hijau, kuning, merah, SC/VSC). |

## 7. Standar Kode & UI

- Tulis kode minimalis, modular, dan mudah diaudit; hindari abstraksi prematur dan boilerplate generik (anti-AI slop).
- Minimalkan komentar redundan yang hanya mengulang apa yang jelas dari nama fungsi/tipe; gunakan komentar hanya untuk invariant fisika, rumus non-trivial, atau alasan keputusan arsitektur.
- Dilarang menambahkan emoji dekoratif atau label UI redundan pada kode, log, HUD, maupun dokumentasi teknis.
- Setiap perubahan lintas crate wajib menjaga kompatibilitas kontrak `TelemetryFrame` yang didefinisikan di `docs/ARCHITECTURE.md`.

## 8. Git Safety

- **Dilarang keras** menjalankan `git commit`, `git push`, atau `git reset --hard` secara otomatis tanpa instruksi eksplisit dari pengguna.
- Jangan membuat direktori `.git` bersarang di dalam subdirektori repositori (termasuk `.agent/skills/`).
