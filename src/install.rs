//! Lays out the built library as CLAP and VST3 plugins in each system's standard folders.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const NAME: &str = "Apollo Voice";
const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const LIBRARY: &str = if cfg!(windows) {
    "apollo_voice.dll"
} else if cfg!(target_os = "macos") {
    "libapollo_voice.dylib"
} else {
    "libapollo_voice.so"
};

/// The library sits next to this program in both a cargo build and a release download.
pub fn find_library() -> Result<PathBuf, String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    [exe.with_file_name(LIBRARY), Path::new("target/release").join(LIBRARY)]
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| format!("{LIBRARY} not found. Run `cargo build --release` first."))
}

fn plist(kind: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>{NAME}</string>
<key>CFBundleIdentifier</key><string>com.github.imabee101.apollo-voice.{kind}</string>
<key>CFBundleName</key><string>{NAME}</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleShortVersionString</key><string>{VERSION}</string>
<key>CFBundleVersion</key><string>{VERSION}</string>
</dict></plist>
"#
    )
}

/// Replaces a file by rename, so a host that has the old one loaded is not disturbed.
fn place(src: &Path, dst: &Path) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{}: {e}", dst.display());
    fs::create_dir_all(dst.parent().ok_or("bad path")?).map_err(fail)?;
    let tmp = dst.with_extension("new");
    fs::copy(src, &tmp).map_err(fail)?;
    fs::rename(&tmp, dst).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e} (close any app using the plugin)", dst.display())
    })
}

fn mac_bundle(lib: &Path, bundle: &Path, kind: &str) -> Result<(), String> {
    let contents = bundle.join("Contents");
    place(lib, &contents.join("MacOS").join(NAME))?;
    let write = |file: &str, text: &str| {
        fs::write(contents.join(file), text).map_err(|e| format!("{file}: {e}"))
    };
    write("Info.plist", &plist(kind))?;
    write("PkgInfo", "BNDL????")?;
    if cfg!(target_os = "macos") {
        // Apple Silicon only loads signed code; "-" is a local, identity-free signature.
        let ok = std::process::Command::new("codesign")
            .args(["--force", "--sign", "-"])
            .arg(bundle)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            return Err(format!("codesign failed for {}", bundle.display()));
        }
    }
    Ok(())
}

/// Writes both plugins for `os` ("linux", "macos" or "windows") and returns their paths.
pub fn write_plugins(
    lib: &Path,
    os: &str,
    clap_dir: &Path,
    vst3_dir: &Path,
) -> Result<[PathBuf; 2], String> {
    let clap = clap_dir.join(format!("{NAME}.clap"));
    let vst3 = vst3_dir.join(format!("{NAME}.vst3"));
    match os {
        "macos" => {
            mac_bundle(lib, &clap, "clap")?;
            mac_bundle(lib, &vst3, "vst3")?;
        }
        "windows" => {
            place(lib, &clap)?;
            place(lib, &vst3.join("Contents/x86_64-win").join(format!("{NAME}.vst3")))?;
        }
        _ => {
            place(lib, &clap)?;
            let arch = format!("Contents/{}-linux", env::consts::ARCH);
            place(lib, &vst3.join(arch).join(format!("{NAME}.so")))?;
        }
    }
    Ok([clap, vst3])
}

/// `install-plugins`: current user only, no administrator rights needed.
pub fn install() -> Result<(), String> {
    let var = |k: &str| env::var(k).map(PathBuf::from).map_err(|_| format!("{k} is not set"));
    let (clap, vst3) = match env::consts::OS {
        "windows" => {
            let common = var("LOCALAPPDATA")?.join("Programs").join("Common");
            (common.join("CLAP"), common.join("VST3"))
        }
        "macos" => {
            let plugins = var("HOME")?.join("Library/Audio/Plug-Ins");
            (plugins.join("CLAP"), plugins.join("VST3"))
        }
        _ => (var("HOME")?.join(".clap"), var("HOME")?.join(".vst3")),
    };
    for p in write_plugins(&find_library()?, env::consts::OS, &clap, &vst3)? {
        println!("Installed {}", p.display());
    }
    println!("Rescan plugins in your audio app, then add \"{NAME}\" to your voice track.");
    Ok(())
}
