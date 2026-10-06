//! System tray icon that turns into a red dot while recording.

use tauri::image::Image;
use tauri::tray::TrayIconBuilder;
use tauri::AppHandle;

const TRAY_ID: &str = "main";
const DOT_SIZE: u32 = 32;

pub fn create(app: &tauri::App) -> tauri::Result<()> {
    let mut builder = TrayIconBuilder::with_id(TRAY_ID).tooltip("cluelyopen");
    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    builder.build(app)?;
    Ok(())
}

pub fn set_recording(app: &AppHandle, recording: bool) {
    let Some(tray) = app.tray_by_id(TRAY_ID) else { return };
    if recording {
        let _ = tray.set_icon(Some(Image::new_owned(red_dot(DOT_SIZE), DOT_SIZE, DOT_SIZE)));
        let _ = tray.set_tooltip(Some("cluelyopen: recording"));
    } else {
        let _ = tray.set_icon(app.default_window_icon().cloned());
        let _ = tray.set_tooltip(Some("cluelyopen"));
    }
}

/// RGBA pixels of a filled red circle on a transparent background.
pub fn red_dot(size: u32) -> Vec<u8> {
    let mut px = vec![0u8; (size * size * 4) as usize];
    let center = (size as f32 - 1.0) / 2.0;
    let radius = size as f32 * 0.42;
    for y in 0..size {
        for x in 0..size {
            let d = ((x as f32 - center).powi(2) + (y as f32 - center).powi(2)).sqrt();
            if d <= radius {
                let i = ((y * size + x) * 4) as usize;
                px[i..i + 4].copy_from_slice(&[220, 38, 38, 255]);
            }
        }
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_dot_is_red_in_the_middle_and_transparent_in_the_corner() {
        let px = red_dot(32);
        assert_eq!(px.len(), 32 * 32 * 4);
        let center = ((16 * 32 + 16) * 4) as usize;
        assert_eq!(&px[center..center + 4], &[220, 38, 38, 255]);
        assert_eq!(&px[0..4], &[0, 0, 0, 0]);
    }
}
