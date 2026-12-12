use glam::Vec2;
use std::time::Instant;

use crate::ui::style;

#[derive(Clone, Debug)]
pub struct Toast {
    pub id: u64,
    pub message: String,
    pub toast_type: ToastType,
    pub created_at: Instant,
    pub position: Vec2,
    pub opacity: f32,
    /// Layout height for bottom stacking (from line heuristic).
    pub height: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToastType {
    Info,
    Success,
    Error,
}

pub struct ToastManager {
    pub toasts: Vec<Toast>,
    next_id: u64,
}

/// Collapse raw reqwest / transport dumps into a short HUD line.
pub fn humanize_api_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let host_hint = extract_url_host(raw);

    if lower.contains("error sending request")
        || lower.contains("connection refused")
        || lower.contains("connect error")
        || lower.contains("tcp connect error")
        || (lower.contains("reqwest::error") && lower.contains("request"))
    {
        return match host_hint {
            Some(host) => format!("Can't reach API at {host}"),
            None => "Can't reach API".to_string(),
        };
    }
    if lower.contains("timed out") || lower.contains("timeout") {
        return match host_hint {
            Some(host) => format!("API timed out ({host})"),
            None => "API timed out".to_string(),
        };
    }
    if lower.contains("dns") || lower.contains("name or service not known") {
        return match host_hint {
            Some(host) => format!("Can't resolve API host ({host})"),
            None => "Can't resolve API host".to_string(),
        };
    }
    if lower.contains("reqwest::error") || raw.contains("Url { scheme:") {
        return match host_hint {
            Some(host) => format!("API request failed ({host})"),
            None => "API request failed".to_string(),
        };
    }

    // Prefer the leading human prefix when a Debug dump was appended.
    if let Some(idx) = raw.find("reqwest::Error") {
        let prefix = raw[..idx].trim().trim_end_matches(':').trim();
        if !prefix.is_empty() {
            return match host_hint {
                Some(host) if prefix.len() < 48 => format!("{prefix} ({host})"),
                _ => truncate_toast(prefix),
            };
        }
    }

    truncate_toast(raw)
}

fn extract_url_host(raw: &str) -> Option<String> {
    // Prefer plain http(s)://host:port in the message.
    if let Some(url_start) = raw.find("http://").or_else(|| raw.find("https://")) {
        let rest = &raw[url_start..];
        let end = rest
            .find(|c: char| c.is_whitespace() || c == ',' || c == '}' || c == '"')
            .unwrap_or(rest.len());
        let url = &rest[..end];
        if let Some(stripped) = url
            .strip_prefix("http://")
            .or_else(|| url.strip_prefix("https://"))
        {
            let hostport = stripped.split('/').next().unwrap_or(stripped);
            if !hostport.is_empty() {
                return Some(hostport.to_string());
            }
        }
    }
    // Debug dumps: url: Url { scheme: "http", host: Some("127.0.0.1"), port: Some(8010), ...
    let host = capture_after(raw, "host: Some(\"")?;
    let port = capture_after(raw, "port: Some(").map(|p| {
        p.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
    });
    match port {
        Some(p) if !p.is_empty() => Some(format!("{host}:{p}")),
        _ => Some(host),
    }
}

fn capture_after<'a>(hay: &'a str, needle: &str) -> Option<String> {
    let start = hay.find(needle)? + needle.len();
    let rest = &hay[start..];
    let end = rest
        .find(|c: char| c == '"' || c == ')' || c == ',' || c == ' ')
        .unwrap_or(rest.len());
    let s = rest[..end].trim();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn truncate_toast(s: &str) -> String {
    const MAX: usize = 96;
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(MAX.saturating_sub(1)).collect();
    out.push('…');
    out
}

impl ToastManager {
    pub fn new() -> Self {
        Self {
            toasts: Vec::new(),
            next_id: 0,
        }
    }

    fn estimate_toast_height(message: &str) -> f32 {
        let chars = message.chars().count() as f32;
        let lines = (chars / style::toast::HEURISTIC_CHARS_PER_LINE).ceil().max(1.0);
        let body_h = lines * (style::font_size::TOOLTIP * style::font_size::LINE_HEIGHT_RATIO);
        (style::toast::CARD_PADDING * 2.0 + body_h)
            .max(style::toast::CARD_MIN_HEIGHT)
            .min(style::toast::CARD_MAX_HEIGHT)
    }

    pub fn show(&mut self, message: String, toast_type: ToastType, viewport_size: Vec2) {
        // Coalesce identical in-flight toasts: refresh timer instead of stacking spam.
        if let Some(existing) = self
            .toasts
            .iter_mut()
            .rev()
            .find(|t| t.toast_type == toast_type && t.message == message)
        {
            existing.created_at = Instant::now();
            existing.opacity = 1.0;
            self.layout_toast_positions(viewport_size);
            return;
        }

        let id = self.next_id;
        self.next_id += 1;

        let height = Self::estimate_toast_height(&message);
        let toast = Toast {
            id,
            message,
            toast_type,
            created_at: Instant::now(),
            position: Vec2::ZERO,
            opacity: 0.0,
            height,
        };

        self.toasts.push(toast);
        // Cap stack so a burst of distinct errors cannot bury chrome.
        const MAX_TOASTS: usize = 3;
        if self.toasts.len() > MAX_TOASTS {
            let drop_n = self.toasts.len() - MAX_TOASTS;
            self.toasts.drain(0..drop_n);
        }
        self.layout_toast_positions(viewport_size);
    }

    fn layout_toast_positions(&mut self, viewport_size: Vec2) {
        let mut acc = style::toast::MARGIN_Y;
        for i in (0..self.toasts.len()).rev() {
            let h = self.toasts[i].height;
            self.toasts[i].position = Vec2::new(
                viewport_size.x - style::toast::CARD_WIDTH - style::toast::MARGIN_X,
                viewport_size.y - acc - h,
            );
            acc += h + style::toast::STACK_GAP;
        }
    }

    pub fn update(&mut self, dt: f32, viewport_size: Vec2) {
        let now = Instant::now();
        let toast_lifetime = 4.0; // 4 seconds
        let fade_in_duration = 0.2; // 0.2 seconds to fade in
        let fade_out_duration = 0.3; // 0.3 seconds to fade out
        
        // Update positions and opacity
        for toast in self.toasts.iter_mut() {
            let elapsed = now.duration_since(toast.created_at).as_secs_f32();

            // Update opacity
            if elapsed < fade_in_duration {
                // Fade in
                toast.opacity = (elapsed / fade_in_duration).min(1.0);
            } else if elapsed > toast_lifetime - fade_out_duration {
                // Fade out
                let fade_out_elapsed = elapsed - (toast_lifetime - fade_out_duration);
                toast.opacity = (1.0 - (fade_out_elapsed / fade_out_duration)).max(0.0);
            } else {
                // Fully visible
                toast.opacity = 1.0;
            }
        }

        // Remove expired toasts
        self.toasts.retain(|toast| {
            let elapsed = now.duration_since(toast.created_at).as_secs_f32();
            elapsed < toast_lifetime
        });

        self.layout_toast_positions(viewport_size);
    }

    pub fn remove(&mut self, id: u64) {
        self.toasts.retain(|t| t.id != id);
    }
}

impl Default for ToastManager {
    fn default() -> Self {
        Self::new()
    }
}
