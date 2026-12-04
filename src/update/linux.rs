use super::cloud::{download_release_asset, fetch_latest_release};
use super::{compare_versions, current_version, UpdateCheckOutcome, UpdateInfo};
use crate::service;
use anyhow::{bail, Context, Result};
use std::cmp::Ordering;
use std::fs;
#[cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "linux")]
use crate::paths::{install_dir, lib_dir, unix_agent_install_targets};

#[cfg(target_os = "linux")]
const UPDATE_SERVICE: &str = "scalattice-agent-update.service";
#[cfg(target_os = "linux")]
const UPDATE_TIMER: &str = "scalattice-agent-update.timer";

pub async fn check_for_update() -> Result<UpdateCheckOutcome> {
    let latest = fetch_latest_release().await?;
    let current = current_version().to_string();
    // Cloud `/latest` is the served channel tip (safeAgentVersion pin or GitHub
    // tip). Install when we are not on that tip — including rollbacks.
    let update_available = compare_versions(&latest.version, &current) != Ordering::Equal;
    let info = UpdateInfo {
        current_version: current,
        latest_version: latest.version,
        latest_tag: latest.tag,
        update_available,
    };
    if update_available {
        Ok(UpdateCheckOutcome::UpdateAvailable(info))
    } else {
        Ok(UpdateCheckOutcome::UpToDate(info))
    }
}

pub async fn install_latest_update(on_progress: &mut (dyn FnMut(&str) + Send)) -> Result<()> {
    let latest = fetch_latest_release().await?;
    let current = current_version().to_string();
    let update_available = compare_versions(&latest.version, &current) != Ordering::Equal;
    if !update_available {
        println!("Already on channel tip (v{current}).");
        on_progress(&format!("Already on channel tip (v{current})."));
        return Ok(());
    }
    let info = UpdateInfo {
        current_version: current,
        latest_version: latest.version.clone(),
        latest_tag: latest.tag.clone(),
        update_available: true,
    };

    #[cfg(target_os = "macos")]
    let asset_name = macos_dmg_name().to_string();
    #[cfg(target_os = "linux")]
    let asset_name = unix_archive_name()?;

    let need = super::disk_need_for_asset(&latest, &asset_name).await;
    // Model caches often fill the disk; free space before download/extract.
    super::ensure_disk_for_update(need).await?;

    // Never stop the live agent (or the CLI's background service) before the
    // download finishes. Doing that on macOS made the machine look frozen as
    // soon as a newer release was detected, and it also raced KeepAlive /
    // tray watchdog restarts while the archive was still downloading.
    #[cfg(target_os = "macos")]
    {
        // Replacing only the Mach-O inside a notarized .app invalidates the
        // bundle signature. Gatekeeper then shows "Unable to open the
        // application". Install the whole signed DMG instead (same artifact as
        // a manual download).
        println!(
            "Downloading Scalattice Agent v{} ({})...",
            info.latest_version,
            macos_dmg_name()
        );
        on_progress("Downloading update.");
        let dmg = download_macos_dmg(&info.latest_tag, &latest).await?;
        super::wait_until_safe_to_apply(on_progress).await?;
        println!("Installing update from signed DMG...");
        crate::state::end_update_drain();
        apply_macos_dmg_update(&dmg)?;
    }
    #[cfg(target_os = "linux")]
    {
        println!(
            "Downloading Scalattice Agent v{} ({})...",
            info.latest_version,
            unix_archive_name()?
        );
        on_progress("Downloading update.");
        let staging = download_and_extract(&info.latest_tag, &latest).await?;
        super::wait_until_safe_to_apply(on_progress).await?;
        println!("Installing update...");
        crate::state::end_update_drain();
        apply_update(&staging)?;
    }
    if running_as_live_agent() {
        println!(
            "Updated to v{}. Live agent will restart onto the new binary.",
            info.latest_version
        );
    } else if crate::service::in_tray_process() {
        println!(
            "Updated to v{}. Restarting Scalattice Agent onto the new binary…",
            info.latest_version
        );
    } else {
        println!(
            "Updated to v{}. Background agent restarted.",
            info.latest_version
        );
    }
    Ok(())
}

pub fn sync_auto_update_timer(enable: bool) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        return crate::service::sync_macos_auto_update(enable);
    }
    #[cfg(target_os = "linux")]
    {
        if !service::background_service_available() {
            if enable {
                bail!("systemd is required to enable automatic updates on Linux");
            }
            return Ok(());
        }

        if enable {
            write_update_units()?;
            run_systemctl(&["--user", "daemon-reload"])?;
            run_systemctl(&["--user", "enable", "--now", UPDATE_TIMER])?;
            println!("Automatic daily updates enabled (systemd timer).");
        } else {
            let _ = run_systemctl(&["--user", "disable", "--now", UPDATE_TIMER]);
            let _ = remove_update_units();
            let _ = run_systemctl(&["--user", "daemon-reload"]);
            println!("Automatic daily updates disabled.");
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn unix_archive_name() -> Result<String> {
    Ok(format!(
        "scalattice-agent-{}.tar.gz",
        unix_release_target()?
    ))
}

#[cfg(target_os = "linux")]
fn unix_release_target() -> Result<&'static str> {
    match std::env::consts::ARCH {
        "x86_64" => Ok("x86_64-unknown-linux-gnu"),
        "aarch64" => Ok("aarch64-unknown-linux-gnu"),
        other => bail!("automatic updates are not supported on Linux arch: {other}"),
    }
}

#[cfg(target_os = "macos")]
fn macos_dmg_name() -> &'static str {
    "ScalatticeAgentSetup-aarch64.dmg"
}

#[cfg(target_os = "macos")]
fn macos_app_name() -> &'static str {
    "Scalattice Agent.app"
}

#[cfg(target_os = "macos")]
fn macos_app_install_root() -> PathBuf {
    // CI update smoke installs under an isolated HOME; production uses /Applications.
    if let Ok(root) = std::env::var("SCALATTICE_MACOS_APP_ROOT") {
        let trimmed = root.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("/Applications")
}

#[cfg(target_os = "macos")]
fn macos_applications_app() -> PathBuf {
    macos_app_install_root().join(macos_app_name())
}

#[cfg(target_os = "macos")]
async fn download_macos_dmg(tag: &str, latest: &super::cloud::LatestRelease) -> Result<PathBuf> {
    let dmg_name = macos_dmg_name();
    let expected = latest.checksums.get(dmg_name).cloned().with_context(|| {
        format!("Cloud release {tag} has no SHA-256 checksum for {dmg_name}; refusing to update")
    })?;
    let work = update_work_dir(tag)?;
    fs::create_dir_all(&work).context("create update work directory")?;
    let dmg_path = work.join(dmg_name);
    download_release_asset(tag, dmg_name, &dmg_path, &expected).await?;
    Ok(dmg_path)
}

/// Mount the notarized DMG and replace the whole `/Applications` bundle.
///
/// Swapping only `Contents/MacOS/scalattice-agent` breaks the Developer ID /
/// notarization seal; Gatekeeper then refuses to open the app ("Unable to open
/// the application").
#[cfg(target_os = "macos")]
fn apply_macos_dmg_update(dmg: &Path) -> Result<()> {
    let self_replace = running_as_live_agent();
    let tray_update = crate::service::in_tray_process();
    if !self_replace && !tray_update {
        service::stop_background_for_update()?;
    }

    let mount = dmg
        .parent()
        .unwrap_or_else(|| Path::new("/tmp"))
        .join(format!("scalattice-dmg-{}", std::process::id()));
    let _ = fs::remove_dir_all(&mount);
    fs::create_dir_all(&mount).context("create DMG mount point")?;

    let attach = Command::new("hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-mountpoint"])
        .arg(&mount)
        .arg(dmg)
        .output()
        .context("run hdiutil attach")?;
    if !attach.status.success() {
        let stderr = String::from_utf8_lossy(&attach.stderr);
        let _ = fs::remove_dir_all(&mount);
        bail!("hdiutil attach failed: {}", stderr.trim());
    }

    let install_result = (|| -> Result<()> {
        let bundled = mount.join(macos_app_name());
        if !bundled.is_dir() {
            bail!(
                "DMG does not contain {} at {}",
                macos_app_name(),
                bundled.display()
            );
        }
        let dest = macos_applications_app();
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).context("create /Applications")?;
        }
        // Stage next to /Applications then swap so a half-copied tree is never left
        // as the live bundle name.
        let staged = dest.with_extension(format!("app.updating.{}", std::process::id()));
        let _ = fs::remove_dir_all(&staged);
        let status = Command::new("ditto")
            .arg(&bundled)
            .arg(&staged)
            .status()
            .context("run ditto to stage updated .app")?;
        if !status.success() {
            let _ = fs::remove_dir_all(&staged);
            bail!("ditto failed copying {}", bundled.display());
        }
        // Drop quarantine if the download path stamped one (Gatekeeper still
        // validates Developer ID + notarization on the staged bundle).
        let _ = Command::new("xattr")
            .args(["-dr", "com.apple.quarantine"])
            .arg(&staged)
            .status();

        let backup = dest.with_extension(format!("app.bak.{}", std::process::id()));
        let _ = fs::remove_dir_all(&backup);
        if dest.exists() {
            fs::rename(&dest, &backup).with_context(|| format!("move aside {}", dest.display()))?;
        }
        if let Err(err) = fs::rename(&staged, &dest) {
            if backup.exists() {
                let _ = fs::rename(&backup, &dest);
            }
            let _ = fs::remove_dir_all(&staged);
            return Err(err).with_context(|| format!("activate {}", dest.display()));
        }
        let _ = fs::remove_dir_all(&backup);

        // Keep ~/.local/bin in sync for CLI / LaunchAgent paths that still
        // point there. Copying the nested-signed Mach-O out of the bundle
        // breaks the seal (zsh: killed). Point at the app binary instead.
        let app_bin = dest.join("Contents/MacOS/scalattice-agent");
        if app_bin.is_file() {
            if let Ok(local) = crate::paths::install_dir().map(|d| d.join("scalattice-agent")) {
                if let Err(err) = link_macos_cli_to_app_binary(&app_bin, &local) {
                    eprintln!(
                        "self-update: could not refresh {}: {err:#}",
                        local.display()
                    );
                }
            }
        }
        Ok(())
    })();

    let _ = Command::new("hdiutil")
        .args(["detach", "-quiet"])
        .arg(&mount)
        .status();
    let _ = fs::remove_dir_all(&mount);
    // Best-effort: DMG file can go after install.
    if let Some(parent) = dmg.parent() {
        let _ = fs::remove_dir_all(parent);
    }

    install_result?;

    if self_replace {
        // Remote control acks then restarts/exits.
    } else if tray_update {
        let _ = service::restart_background_after_update();
        relaunch_macos_tray_after_update();
        std::process::exit(0);
    } else {
        service::restart_background_after_update()?;
    }
    Ok(())
}

/// Point `~/.local/bin/scalattice-agent` at the sealed .app executable.
///
/// Copying that Mach-O out of the bundle invalidates the nested signature
/// (`invalid Info.plist` / `zsh: killed` on macOS 26).
#[cfg(any(target_os = "macos", test))]
fn link_macos_cli_to_app_binary(app_bin: &Path, local: &Path) -> Result<()> {
    if let Some(parent) = local.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create CLI install directory {}", parent.display()))?;
    }
    if let Ok(meta) = fs::symlink_metadata(local) {
        if meta.file_type().is_symlink() && fs::read_link(local).ok().as_deref() == Some(app_bin) {
            return Ok(());
        }
        fs::remove_file(local).with_context(|| format!("remove existing {}", local.display()))?;
    }
    std::os::unix::fs::symlink(app_bin, local)
        .with_context(|| format!("symlink {} -> {}", local.display(), app_bin.display()))?;
    Ok(())
}

#[cfg(target_os = "linux")]
async fn download_and_extract(tag: &str, latest: &super::cloud::LatestRelease) -> Result<PathBuf> {
    let archive_name = unix_archive_name()?;
    let expected = latest
        .checksums
        .get(&archive_name)
        .cloned()
        .with_context(|| {
            format!("Cloud release {tag} has no SHA-256 checksum for {archive_name}; refusing to update")
        })?;
    let work = update_work_dir(tag)?;
    fs::create_dir_all(&work).context("create update work directory")?;
    let archive_path = work.join(&archive_name);
    download_release_asset(tag, &archive_name, &archive_path, &expected).await?;

    let staging = work.join("staging");
    fs::create_dir_all(&staging).context("create update staging directory")?;
    if let Err(err) = extract_tarball(&archive_path, &staging) {
        let _ = fs::remove_dir_all(&work);
        return Err(err);
    }
    Ok(staging)
}

fn update_work_dir(tag: &str) -> Result<PathBuf> {
    let safe_tag = tag.replace('/', "_");
    let unique = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    Ok(std::env::temp_dir()
        .join("scalattice")
        .join("updates")
        .join(safe_tag)
        .join(unique))
}

#[cfg(target_os = "linux")]
fn extract_tarball(archive: &Path, dest: &Path) -> Result<()> {
    // Prefer in-process extract: systemd user units often run with a PATH that
    // does not include `tar` (ENOENT → "run tar to extract… No such file or directory").
    match extract_tarball_rust(archive, dest) {
        Ok(()) => return Ok(()),
        Err(rust_err) => {
            if let Some(tar_bin) = resolve_tar_binary() {
                let status = Command::new(&tar_bin)
                    .arg("-xzf")
                    .arg(archive)
                    .arg("-C")
                    .arg(dest)
                    .status()
                    .with_context(|| {
                        format!(
                            "run {} to extract release archive (rust extract also failed: {rust_err:#})",
                            tar_bin.display()
                        )
                    })?;
                if status.success() {
                    return Ok(());
                }
                bail!(
                    "{} failed extracting {} (rust extract also failed: {rust_err:#})",
                    tar_bin.display(),
                    archive.display()
                );
            }
            return Err(rust_err).context(
                "extract release archive (no tar binary on PATH either; install tar or use a full agent build)",
            );
        }
    }
}

#[cfg(target_os = "linux")]
fn extract_tarball_rust(archive: &Path, dest: &Path) -> Result<()> {
    use flate2::read::GzDecoder;
    use tar::Archive;

    let file = fs::File::open(archive)
        .with_context(|| format!("open release archive {}", archive.display()))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    archive
        .unpack(dest)
        .with_context(|| format!("unpack release archive into {}", dest.display()))?;

    // Some releases nest files under a top-level directory: flatten one level if needed.
    let direct_bin = dest.join("scalattice-agent");
    if direct_bin.is_file() {
        return Ok(());
    }
    let entries: Vec<_> = fs::read_dir(dest)
        .with_context(|| format!("read staging {}", dest.display()))?
        .filter_map(|e| e.ok())
        .collect();
    if entries.len() == 1 && entries[0].path().is_dir() {
        let nested = entries[0].path();
        let nested_bin = nested.join("scalattice-agent");
        if nested_bin.is_file() {
            for entry in fs::read_dir(&nested).context("read nested release directory")? {
                let entry = entry?;
                let name = entry.file_name();
                let from = entry.path();
                let to = dest.join(&name);
                if from.is_dir() {
                    copy_dir_recursive(&from, &to)?;
                } else {
                    fs::copy(&from, &to)
                        .with_context(|| format!("flatten {}", name.to_string_lossy()))?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn copy_dir_recursive(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&entry.path(), &dest)?;
        } else {
            fs::copy(entry.path(), &dest)?;
        }
    }
    Ok(())
}

/// Replace install lib tree (including `backends/` ggml modules) without
/// truncating mapped inodes of the running updater process.
#[cfg(target_os = "linux")]
fn copy_lib_tree(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from).with_context(|| format!("read {}", from.display()))? {
        let entry = entry?;
        let name = entry.file_name();
        let dest = to.join(&name);
        if entry.file_type()?.is_dir() {
            copy_lib_tree(&entry.path(), &dest)
                .with_context(|| format!("replace library dir {}", name.to_string_lossy()))?;
        } else {
            replace_unix_file(&entry.path(), &dest)
                .with_context(|| format!("replace library {}", name.to_string_lossy()))?;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn create_lib_symlinks(lib_dir: &Path) -> Result<()> {
    let symlinks = [
        ("libggml-base.so", "libggml.so"),
        ("libggml-base.so.0", "libggml.so.0"),
        ("libllama-common.so", "libllama.so"),
        ("libllama-common.so.0", "libllama.so.0"),
    ];

    for (target, link_name) in &symlinks {
        let target_path = lib_dir.join(target);
        let link_path = lib_dir.join(link_name);
        
        if target_path.exists() && !link_path.exists() {
            std::os::unix::fs::symlink(target, &link_path)
                .with_context(|| format!("create symlink {} -> {}", link_name, target))?;
            println!("Created symlink: {} -> {}", link_name, target);
        }
    }

    let backends_dir = lib_dir.join("backends");
    if backends_dir.is_dir() {
        for (target, link_name) in &symlinks {
            let target_path = backends_dir.join(target);
            let link_path = backends_dir.join(link_name);
            
            if target_path.exists() && !link_path.exists() {
                std::os::unix::fs::symlink(target, &link_path)
                    .with_context(|| format!("create backends symlink {} -> {}", link_name, target))?;
                println!("Created backends symlink: {} -> {}", link_name, target);
            }
        }
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn resolve_tar_binary() -> Option<PathBuf> {
    const CANDIDATES: &[&str] = &["/usr/bin/tar", "/bin/tar", "/usr/local/bin/tar"];
    for path in CANDIDATES {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    // Last resort: whatever PATH the process has (often empty/minimal under systemd).
    Command::new("tar")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|_| PathBuf::from("tar"))
}

/// Image and speech runners ship in the release archive beside the agent.
/// They are installed with every update, whether or not this machine has an
/// image or speech model enabled yet.
#[cfg(target_os = "linux")]
fn install_bundled_runtimes(staging: &Path) -> Result<()> {
    let install = install_dir().context("resolve install directory")?;
    for name in ["sd", "tts"] {
        let source = staging.join(name);
        if !source.is_dir() {
            continue;
        }
        let dest = install.join(name);
        if dest.exists() {
            fs::remove_dir_all(&dest)
                .with_context(|| format!("replace {}", dest.display()))?;
        }
        copy_dir_recursive(&source, &dest)
            .with_context(|| format!("install {name} runtime"))?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn apply_update(staging: &Path) -> Result<()> {
    let source_bin = staging.join("scalattice-agent");
    if !source_bin.is_file() {
        bail!(
            "release archive did not contain scalattice-agent at {}",
            source_bin.display()
        );
    }

    // Install updater binary if present in the archive
    let source_updater = staging.join("scalattice-updater");
    if source_updater.is_file() {
        if let Ok(install) = install_dir() {
            let dest_updater = install.join("scalattice-updater");
            match replace_unix_binary(&source_updater, &dest_updater) {
                Ok(()) => println!("Installed updater binary"),
                Err(e) => eprintln!("Warning: could not install updater: {e}"),
            }
        }
    }

    // Try using external updater for safer updates with rollback support
    if let Ok(()) = try_external_updater(&source_bin, staging) {
        return Ok(());
    }

    // Fallback to direct update if updater not available
    println!("External updater not available, using direct update...");

    // Remote/website update runs inside `foreground` (the live agent). Stopping the
    // systemd/launchd unit here kills this process before the binary is replaced  -
    // that is why Linux force-update from the dashboard failed while Windows
    // (detached installer) worked. CLI `scalattice-agent update` is a separate
    // process and should still stop the service first: but only once we are
    // ready to replace files (download already finished above).
    let self_replace = running_as_live_agent();
    let tray_update = crate::service::in_tray_process();
    if !self_replace && !tray_update {
        service::stop_background_for_update()?;
    }

    // Linux: rename over ~/.local/bin is enough (systemd unit points there).
    // macOS: launchd often execs the .app bundle binary, not ~/.local/bin  -
    // replacing only install_dir left KeepAlive restarting the old image.
    let targets = unix_agent_install_targets().context("resolve install targets")?;
    let mut replaced = 0usize;
    let mut last_err: Option<anyhow::Error> = None;
    for dest_bin in &targets {
        match replace_unix_binary(&source_bin, dest_bin) {
            Ok(()) => {
                // Role hardlinks (scalattice-slot-*, scalattice-tray) pin the old
                // inode across rename — drop stale ones so kids/tray re-link.
                crate::supervisor::worker_job::clear_role_images(dest_bin);
                replaced += 1;
            }
            Err(err) => {
                eprintln!(
                    "self-update: could not replace {}: {err:#}",
                    dest_bin.display()
                );
                last_err = Some(err);
            }
        }
    }
    if replaced == 0 {
        if let Some(err) = last_err {
            return Err(err);
        }
        bail!("failed to replace scalattice-agent at any install location");
    }

    let source_lib = staging.join("lib");
    if source_lib.is_dir() {
        let dest_lib = lib_dir().context("resolve library directory")?;
        fs::create_dir_all(&dest_lib).context("create library directory")?;
        copy_lib_tree(&source_lib, &dest_lib).context("replace bundled libraries")?;
        create_lib_symlinks(&dest_lib).context("create library symlinks")?;
    }
    install_bundled_runtimes(staging)?;

    if self_replace {
        // Caller (remote control) acks then restarts/exits so systemd picks up the
        // new binary. Restarting here would race the websocket ack.
    } else if tray_update {
        // Tray already mapped the old binary. Restart the worker onto the new
        // image, then exit this tray process (Windows does the same via the
        // detached Inno setup). Relaunch the panel so the menu-bar icon returns.
        let _ = service::restart_background_after_update();
        fs::remove_dir_all(staging.parent().unwrap_or(staging)).ok();
        relaunch_macos_tray_after_update();
        std::process::exit(0);
    } else {
        service::restart_background_after_update()?;
    }
    fs::remove_dir_all(staging.parent().unwrap_or(staging)).ok();
    Ok(())
}

#[cfg(target_os = "linux")]
fn try_external_updater(source_bin: &Path, staging: &Path) -> Result<()> {
    use std::process::Command;

    let install = install_dir().context("resolve install directory")?;
    let updater = install.join("scalattice-updater");
    
    if !updater.is_file() {
        anyhow::bail!("updater not found at {}", updater.display());
    }

    println!("Using external updater for safe installation...");
    
    // Stop the agent before update
    let self_replace = running_as_live_agent();
    let tray_update = crate::service::in_tray_process();
    if !self_replace && !tray_update {
        service::stop_background_for_update()?;
    }

    // Install libraries first
    let source_lib = staging.join("lib");
    if source_lib.is_dir() {
        let dest_lib = lib_dir().context("resolve library directory")?;
        fs::create_dir_all(&dest_lib).context("create library directory")?;
        copy_lib_tree(&source_lib, &dest_lib).context("replace bundled libraries")?;
        create_lib_symlinks(&dest_lib).context("create library symlinks")?;
    }
    install_bundled_runtimes(staging)?;

    // Delegate agent binary update to external updater
    let status = Command::new(&updater)
        .arg("install")
        .arg(source_bin)
        .status()
        .context("failed to run updater")?;

    if !status.success() {
        anyhow::bail!("updater failed with exit code: {:?}", status.code());
    }

    println!("\n✓ Update installed successfully with automatic rollback protection.");
    println!("  The updater will monitor the new version for crashes.");
    println!("  If problems occur within 10 minutes, automatic rollback will trigger.");
    println!("\nTo manually rollback: scalattice-updater rollback");
    println!("To monitor health: scalattice-updater monitor");

    // Restart agent
    if self_replace {
        // Remote control will handle restart
    } else if tray_update {
        let _ = service::restart_background_after_update();
        fs::remove_dir_all(staging.parent().unwrap_or(staging)).ok();
        relaunch_macos_tray_after_update();
        std::process::exit(0);
    } else {
        service::restart_background_after_update()?;
        
        // Launch monitor in background
        println!("\nStarting background health monitor...");
        Command::new(&updater)
            .arg("monitor")
            .spawn()
            .ok();
    }
    
    fs::remove_dir_all(staging.parent().unwrap_or(staging)).ok();
    Ok(())
}

/// Best-effort: reopen the macOS tray app a moment after this process exits.
#[cfg(target_os = "macos")]
fn relaunch_macos_tray_after_update() {
    use std::os::unix::process::CommandExt;
    let app = PathBuf::from("/Applications/Scalattice Agent.app");
    if !app.is_dir() {
        return;
    }
    let mut cmd = Command::new("/bin/sh");
    // `open <path.app>` relaunches the bundle; `-a` expects a display name.
    cmd.arg("-c").arg(format!(
        "sleep 1; open {}",
        shell_single_quote(&app.display().to_string())
    ));
    let _ = cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn();
}

#[cfg(target_os = "macos")]
fn shell_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

#[cfg(not(target_os = "macos"))]
fn relaunch_macos_tray_after_update() {}

/// True when this process is the long-lived agent (`foreground`), not the CLI updater.
fn running_as_live_agent() -> bool {
    std::env::args().any(|arg| arg == "foreground")
}

#[cfg(target_os = "linux")]
fn replace_unix_binary(source: &Path, dest: &Path) -> Result<()> {
    replace_unix_file_with_mode(source, dest, Some(0o755))
}

/// Replace `dest` without truncating an inode a running process still has mapped.
///
/// `fs::copy` onto an existing file truncates that inode. The CLI updater is the
/// same CUDA-linked binary as the agent, with `$ORIGIN/../lib/scalattice` already
/// mapped, so overwriting those `.so` files in place SIGSEGVs after "success"
/// (`returncode -11`). Rename keeps the old inode alive until this process exits.
#[cfg(target_os = "linux")]
fn replace_unix_file(source: &Path, dest: &Path) -> Result<()> {
    replace_unix_file_with_mode(source, dest, None)
}

#[cfg(target_os = "linux")]
fn replace_unix_file_with_mode(source: &Path, dest: &Path, mode: Option<u32>) -> Result<()> {
    let parent = dest.parent().context("install parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create install directory {}", parent.display()))?;
    let tmp = parent.join(format!(
        "{}.update.{}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("scalattice-file"),
        std::process::id()
    ));
    fs::copy(source, &tmp).with_context(|| format!("copy new file to {}", tmp.display()))?;
    if let Some(mode) = mode {
        fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))
            .context("set permissions on new file")?;
    }
    match fs::rename(&tmp, dest) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            // Unlink first so a fallback never writes through a mapped inode.
            let _ = fs::remove_file(dest);
            let replaced = fs::rename(&tmp, dest).or_else(|_| {
                fs::copy(&tmp, dest).and_then(|_| {
                    if let Some(mode) = mode {
                        fs::set_permissions(dest, fs::Permissions::from_mode(mode))?;
                    }
                    let _ = fs::remove_file(&tmp);
                    Ok(())
                })
            });
            replaced.with_context(|| {
                format!("replace {} (rename failed: {rename_err})", dest.display())
            })?;
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
fn write_update_units() -> Result<()> {
    let home = crate::paths::os_user_home()?;
    let unit_dir = home.join(".config/systemd/user");
    fs::create_dir_all(&unit_dir).context("create systemd user unit directory")?;

    let bin = crate::paths::resolve_agent_binary().unwrap_or_else(|_| {
        crate::paths::install_dir()
            .map(|d| d.join("scalattice-agent"))
            .unwrap_or_else(|_| PathBuf::from("scalattice-agent"))
    });

    let service = format!(
        "[Unit]\n\
Description=Check for Scalattice Agent updates\n\
\n\
[Service]\n\
Type=oneshot\n\
ExecStart={} update\n",
        bin.display()
    );

    let timer = "[Unit]\n\
Description=Daily Scalattice Agent update check\n\
\n\
[Timer]\n\
OnCalendar=daily\n\
Persistent=true\n\
RandomizedDelaySec=12h\n\
\n\
[Install]\n\
WantedBy=timers.target\n";

    fs::write(unit_dir.join(UPDATE_SERVICE), service)?;
    fs::write(unit_dir.join(UPDATE_TIMER), timer)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn remove_update_units() -> Result<()> {
    let home = crate::paths::os_user_home()?;
    let unit_dir = home.join(".config/systemd/user");
    let _ = fs::remove_file(unit_dir.join(UPDATE_SERVICE));
    let _ = fs::remove_file(unit_dir.join(UPDATE_TIMER));
    Ok(())
}

#[cfg(target_os = "linux")]
fn run_systemctl(args: &[&str]) -> Result<()> {
    let output = Command::new("systemctl")
        .args(args)
        .output()
        .context("failed to run systemctl")?;
    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!(if stderr.is_empty() {
            format!("systemctl {} failed", args.join(" "))
        } else {
            stderr
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::link_macos_cli_to_app_binary;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn replaces_copied_binary_with_symlink() {
        let root = std::env::temp_dir().join(format!("scalattice-link-cli-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let app_bin = root.join("app-bin");
        let local = root.join("local-bin");
        fs::write(&app_bin, b"agent").unwrap();
        fs::write(&local, b"old-copy").unwrap();

        link_macos_cli_to_app_binary(&app_bin, &local).unwrap();
        assert!(local.symlink_metadata().unwrap().file_type().is_symlink());
        assert_eq!(fs::read_link(&local).unwrap(), app_bin);
        assert_eq!(fs::read(&local).unwrap(), b"agent");

        link_macos_cli_to_app_binary(&app_bin, &local).unwrap();
        assert_eq!(fs::read_link(&local).unwrap(), app_bin);

        let other = root.join("other-bin");
        fs::write(&other, b"other").unwrap();
        let _ = fs::remove_file(&local);
        symlink(&other, &local).unwrap();
        link_macos_cli_to_app_binary(&app_bin, &local).unwrap();
        assert_eq!(fs::read_link(&local).unwrap(), app_bin);

        let _ = fs::remove_dir_all(&root);
    }
}
