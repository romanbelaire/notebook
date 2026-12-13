//! Notepad collaboration sidecar (`{id}.collab.json`) matching Python `app.harness.collab`.

use crate::persistence::get_data_subdir;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::SystemTime;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CollabFile {
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub comments: Vec<CollabComment>,
    #[serde(default)]
    pub suggestions: Vec<CollabSuggestion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollabComment {
    pub id: String,
    #[serde(default)]
    pub block_id: Option<String>,
    #[serde(default)]
    pub start: usize,
    #[serde(default)]
    pub end: usize,
    pub body: String,
    #[serde(default = "agent_author")]
    pub author: String,
    #[serde(default)]
    pub resolved: bool,
    #[serde(default)]
    pub created_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollabSuggestion {
    pub id: String,
    pub block_id: String,
    pub start: usize,
    pub end: usize,
    pub old_text: String,
    pub new_text: String,
    #[serde(default = "agent_author")]
    pub author: String,
    pub status: String,
    #[serde(default)]
    pub created_at: f64,
}

fn agent_author() -> String {
    "agent".to_string()
}

pub struct CollabPersistence;

impl CollabPersistence {
    fn path(document_id: &str) -> Result<PathBuf, std::io::Error> {
        let dir = get_data_subdir("documents")?;
        Ok(dir.join(format!("{}.collab.json", document_id)))
    }

    pub fn load(document_id: &str) -> Result<CollabFile, Box<dyn std::error::Error>> {
        let path = Self::path(document_id)?;
        if !path.exists() {
            return Ok(CollabFile::default());
        }
        let json = fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&json)?)
    }

    pub fn save(document_id: &str, data: &mut CollabFile) -> Result<(), Box<dyn std::error::Error>> {
        let path = Self::path(document_id)?;
        data.revision = data.revision.saturating_add(1);
        let json = serde_json::to_string_pretty(data)?;
        fs::write(&path, json)?;
        Ok(())
    }

    pub fn document_mtime(document_id: &str) -> Option<SystemTime> {
        let dir = get_data_subdir("documents").ok()?;
        let doc_path = dir.join(format!("{}.json", document_id));
        let mut mtime = fs::metadata(&doc_path).ok()?.modified().ok();
        if let Ok(collab) = Self::path(document_id) {
            if let Ok(meta) = fs::metadata(&collab) {
                if let Ok(cm) = meta.modified() {
                    mtime = Some(match mtime {
                        Some(dm) => dm.max(cm),
                        None => cm,
                    });
                }
            }
        }
        mtime
    }

    pub fn pending_suggestions(data: &CollabFile) -> Vec<&CollabSuggestion> {
        data.suggestions
            .iter()
            .filter(|s| s.status == "pending")
            .collect()
    }

    pub fn open_comments(data: &CollabFile) -> Vec<&CollabComment> {
        data.comments.iter().filter(|c| !c.resolved).collect()
    }
}
