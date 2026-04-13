# Yulie CLI

CLI AI lokal milik **Yulie Sekuritas Indonesia** berbasis engine inference `llama.cpp`, dengan binary utama bernama `yulie`.

Tujuan repo ini:

- Menjalankan model GGUF lokal lewat perintah `yulie`
- Menyimpan model default secara persisten
- Mendukung switch model langsung dari CLI dengan `/model`
- Tetap memakai core inference C/C++ dari `llama.cpp`, tapi UX CLI-nya sudah diproduct-kan untuk Yulie

## Fitur

- Binary utama: `yulie`
- Auto-discovery model GGUF lokal
- Persistent config di:
  - macOS/Linux: `~/.yulie/config.json`
  - Windows: `%LOCALAPPDATA%\YulieCLI\config.json`
- Slash commands:
  - `/model`
  - `/models`
  - `/doctor`
  - `/clear`
  - `/regen`
  - `/read`
  - `/glob`
  - `/image`
  - `/audio`
- Default system prompt untuk kebutuhan internal Yulie
- Model yang dipilih sekali akan jadi default run berikutnya

## Quick Start

### Windows

Build dan install ke PATH user:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install-windows.ps1
```

Kalau model GGUF sudah ada di path tertentu:

```powershell
yulie -m C:\path\ke\model.gguf
```

Sesudah itu berikutnya cukup:

```powershell
yulie
```

Yulie akan scan model di lokasi berikut:

- `%LOCALAPPDATA%\YulieCLI\models`
- `.\models`
- `.\gguf`
- folder `models` di sekitar binary/build

### macOS

```bash
./scripts/install-macos.sh
```

Kalau pertama kali mau set model default:

```bash
yulie -m /path/ke/model.gguf
```

## Build Manual

### Windows

```powershell
cmake -S . -B build -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --config Release --target yulie
```

Binary hasil build biasanya ada di salah satu lokasi ini:

- `build\bin\yulie.exe`
- `build\bin\Release\yulie.exe`

### macOS

```bash
cmake -S . -B build -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON
cmake --build build --target yulie -j
```

Binary hasil build:

```bash
./build/bin/yulie
```

## Cara Pakai

Jalankan langsung:

```bash
yulie
```

Set atau ganti model:

```text
/model
/model 2
/model qwen2.5-7b-instruct-q4-k-m
/model C:\models\qwen.gguf
```

Lihat model lokal yang terdeteksi:

```text
/models
```

Lihat path config, home, executable, dan scan roots:

```text
/doctor
```

Tambahkan file ke context:

```text
/read app.py
/glob src/**/*.ts
```

## Catatan Model

- Hanya file `.gguf` yang dianggap kandidat model.
- File kecil dan file tokenizer seperti `ggml-vocab-*` diabaikan dari auto-discovery.
- Kalau belum ada model aktif, `yulie` akan:
  - pakai model default yang tersimpan, atau
  - pilih otomatis kalau cuma ada satu model, atau
  - minta lu pilih kalau ada beberapa model lokal

## Struktur Penting

- `tools/cli/cli.cpp`:
  implementasi utama `yulie`
- `tools/cli/CMakeLists.txt`:
  target binary `yulie`
- `scripts/install-windows.ps1`:
  build + install ke Windows PATH user
- `scripts/install-macos.sh`:
  build + install ke macOS

## Basis Engine

Repo ini memakai source `llama.cpp` sebagai fondasi inference engine.

- Upstream: `https://github.com/ggml-org/llama.cpp`
- License upstream: MIT
- File `LICENSE` tetap dipertahankan

Secara praktik, repo ini adalah productized fork untuk kebutuhan CLI internal Yulie Sekuritas Indonesia.
