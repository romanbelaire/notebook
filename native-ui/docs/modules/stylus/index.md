# Stylus Module

The `stylus/` module provides the rich text editor system.

## Module Structure

```
stylus/
├── editor.rs      # Text editor (+ DrawingPad stroke input)
├── document.rs    # Document model
├── block.rs       # Block types / content (incl. DrawingPad)
├── cursor.rs      # Cursor management
├── formatting.rs  # Text formatting
├── commands.rs    # Slash commands
└── renderer.rs    # Rendering
```

## Stylus Editor

The Stylus editor provides:
- Multi-block text editing
- Markdown support
- Rich formatting
- Cursor and selection
- **DrawingPad** freehand canvas (`/drawing` / `/canvas`): strokes persist in the document JSON; Backspace undoes the last stroke

## DrawingPad content shape

```json
{
  "DrawingPad": {
    "width": 640.0,
    "height": 240.0,
    "strokes": [
      {
        "points": [{"x": 10.0, "y": 20.0}, {"x": 30.0, "y": 40.0}],
        "color": [0.92, 0.90, 0.82, 1.0],
        "width": 2.5
      }
    ],
    "image_base64": null
  }
}
```

Agent APIs: `notepad_block_insert` / `notepad_block_update` with `block_type=DrawingPad` and optional `drawing=…`.

## Related Documentation

- [Text Editor](../ui/text_editor.md)

