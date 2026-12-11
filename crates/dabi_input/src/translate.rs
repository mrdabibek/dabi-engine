//! Optional `winit` -> [`InputEvent`] translation (feature `winit`).
//!
//! Only available with the optional `winit` feature enabled; the
//! default build of this crate has no `winit` dependency.
//! [`translate_window_event`] is the entry point hosts call from
//! their `winit` event forwarding (e.g. `dabi_platform`'s
//! `run_windowed_full` events closure) and feed any `Some` result
//! into [`InputState::feed`](crate::InputState::feed).
//!
//! # Mapping (winit 0.30.13, verified against the registry sources
//! `src/keyboard.rs` / `src/event.rs`)
//!
//! Keyboard (`KeyboardInput`, matched on the *physical* key so the
//! position is layout-independent): winit `KeyCode::KeyA`, `KeyB`,
//! `KeyC`, `KeyD`, `KeyE`, `KeyF`, `KeyR`, `KeyW`, `KeyS`, `Space`,
//! `Enter`, `Escape`, `ArrowUp`, `ArrowDown`, `ArrowLeft`,
//! `ArrowRight`, `Tab`, `Backspace`, `Digit1`, `Digit2`, `Digit3`
//! map to the same-named [`KeyCode`](crate::KeyCode) variants;
//! `ShiftLeft`/`ShiftRight` both map to `Shift`,
//! `ControlLeft`/`ControlRight` to `Ctrl`, and `AltLeft`/`AltRight`
//! to `Alt` (the abstract modifiers are platform-normalised, per
//! the [`KeyCode`](crate::KeyCode) docs). `Pressed` becomes
//! [`InputEvent::KeyPressed`], `Released` becomes
//! [`InputEvent::KeyReleased`]. Key *repeat* events
//! (`KeyEvent.repeat == true`) also become `KeyPressed` on purpose:
//! [`InputState::feed`](crate::InputState::feed) dedups repeats of
//! an already-held key (no new press edge), so filtering repeats
//! here would be redundant. Every other physical key — including
//! the remaining letters/digits, function keys, numpad keys,
//! `Super*`, and `PhysicalKey::Unidentified` — yields `None`
//! (the abstract [`KeyCode`](crate::KeyCode) subset cannot name
//! it; grow the subset deliberately when a slice needs a key).
//!
//! Mouse (`MouseInput`): `MouseButton::Left`, `Right`, `Middle`
//! map to the same-named abstract buttons with
//! `Pressed` -> [`InputEvent::MousePressed`] and `Released` ->
//! [`InputEvent::MouseReleased`]. `Back`, `Forward`, and
//! `Other(_)` yield `None`.
//!
//! Focus: `Focused(false)` becomes [`InputEvent::FocusLost`]
//! (clears all held controls in [`InputState`], so keys released
//! while unfocused cannot stick); `Focused(true)` yields `None`.
//!
//! Everything else (cursor motion, resize, redraw requests, IME,
//! gestures, ...) yields `None`.
//!
//! # Testability note
//!
//! winit's `KeyEvent` cannot be constructed outside the `winit`
//! crate (its `platform_specific` field is `pub(crate)`), so the
//! keyboard path is factored into [`translate_key`] /
//! [`map_physical_key`] helpers that take the decomposed
//! `PhysicalKey` + `ElementState` and are unit-tested directly;
//! the `KeyboardInput` arm of [`translate_window_event`] is a
//! one-line delegation to [`translate_key`]. Mouse/focus/other
//! window events are tested through [`translate_window_event`]
//! itself (`DeviceId::dummy()` exists for exactly this).

use winit::event::{ElementState, KeyEvent, MouseButton as WinitMouseButton, WindowEvent};
use winit::keyboard::{KeyCode as WinitKeyCode, PhysicalKey};

use crate::{InputEvent, KeyCode, MouseButton};

/// Translate one winit window event into an abstract
/// [`InputEvent`], or `None` when the event is unmapped (see the
/// module docs for the exact mapping table). Repeat key presses
/// translate to [`InputEvent::KeyPressed`] like any press;
/// [`InputState::feed`](crate::InputState::feed) suppresses the
/// resulting duplicate edge.
#[must_use]
pub fn translate_window_event(event: &WindowEvent) -> Option<InputEvent> {
    match event {
        WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    physical_key,
                    state,
                    ..
                },
            ..
        } => translate_key(*physical_key, *state),
        WindowEvent::MouseInput { state, button, .. } => translate_mouse(*state, *button),
        WindowEvent::Focused(false) => Some(InputEvent::FocusLost),
        _ => None,
    }
}

/// Translate a decomposed winit key press/release. `repeat` is
/// deliberately not a parameter: repeats arrive as `Pressed` here
/// and are deduped by [`InputState::feed`](crate::InputState::feed).
pub(crate) fn translate_key(physical_key: PhysicalKey, state: ElementState) -> Option<InputEvent> {
    let code = map_physical_key(physical_key)?;
    Some(match state {
        ElementState::Pressed => InputEvent::KeyPressed(code),
        ElementState::Released => InputEvent::KeyReleased(code),
    })
}

/// Map a winit physical key to the abstract [`KeyCode`] subset;
/// unmapped keys (and `PhysicalKey::Unidentified`) yield `None`.
pub(crate) fn map_physical_key(physical_key: PhysicalKey) -> Option<KeyCode> {
    match physical_key {
        PhysicalKey::Code(code) => map_key_code(code),
        PhysicalKey::Unidentified(_) => None,
    }
}

/// The winit->abstract key table (see module docs). winit's
/// `KeyCode` is `#[non_exhaustive]`, so the wildcard arm is
/// required and covers every unmapped key.
fn map_key_code(code: WinitKeyCode) -> Option<KeyCode> {
    Some(match code {
        WinitKeyCode::KeyA => KeyCode::A,
        WinitKeyCode::KeyB => KeyCode::B,
        WinitKeyCode::KeyC => KeyCode::C,
        WinitKeyCode::KeyD => KeyCode::D,
        WinitKeyCode::KeyE => KeyCode::E,
        WinitKeyCode::KeyF => KeyCode::F,
        WinitKeyCode::KeyR => KeyCode::R,
        WinitKeyCode::KeyW => KeyCode::W,
        WinitKeyCode::KeyS => KeyCode::S,
        WinitKeyCode::Space => KeyCode::Space,
        WinitKeyCode::Enter => KeyCode::Enter,
        WinitKeyCode::Escape => KeyCode::Escape,
        WinitKeyCode::ArrowUp => KeyCode::ArrowUp,
        WinitKeyCode::ArrowDown => KeyCode::ArrowDown,
        WinitKeyCode::ArrowLeft => KeyCode::ArrowLeft,
        WinitKeyCode::ArrowRight => KeyCode::ArrowRight,
        WinitKeyCode::ShiftLeft | WinitKeyCode::ShiftRight => KeyCode::Shift,
        WinitKeyCode::ControlLeft | WinitKeyCode::ControlRight => KeyCode::Ctrl,
        WinitKeyCode::AltLeft | WinitKeyCode::AltRight => KeyCode::Alt,
        WinitKeyCode::Tab => KeyCode::Tab,
        WinitKeyCode::Backspace => KeyCode::Backspace,
        WinitKeyCode::Digit1 => KeyCode::Digit1,
        WinitKeyCode::Digit2 => KeyCode::Digit2,
        WinitKeyCode::Digit3 => KeyCode::Digit3,
        _ => return None,
    })
}

/// Translate a decomposed winit mouse-button press/release.
pub(crate) fn translate_mouse(state: ElementState, button: WinitMouseButton) -> Option<InputEvent> {
    let button = match button {
        WinitMouseButton::Left => MouseButton::Left,
        WinitMouseButton::Right => MouseButton::Right,
        WinitMouseButton::Middle => MouseButton::Middle,
        WinitMouseButton::Back | WinitMouseButton::Forward | WinitMouseButton::Other(_) => {
            return None;
        }
    };
    Some(match state {
        ElementState::Pressed => InputEvent::MousePressed(button),
        ElementState::Released => InputEvent::MouseReleased(button),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::event::DeviceId;
    use winit::keyboard::NativeKeyCode;

    fn physical(code: WinitKeyCode) -> PhysicalKey {
        PhysicalKey::Code(code)
    }

    #[test]
    fn mapped_keys_translate_in_both_directions() {
        // (winit physical code, abstract key) — the full documented
        // table, including both sides of each normalised modifier.
        let table = [
            (WinitKeyCode::KeyA, KeyCode::A),
            (WinitKeyCode::KeyB, KeyCode::B),
            (WinitKeyCode::KeyC, KeyCode::C),
            (WinitKeyCode::KeyD, KeyCode::D),
            (WinitKeyCode::KeyE, KeyCode::E),
            (WinitKeyCode::KeyF, KeyCode::F),
            (WinitKeyCode::KeyR, KeyCode::R),
            (WinitKeyCode::KeyW, KeyCode::W),
            (WinitKeyCode::KeyS, KeyCode::S),
            (WinitKeyCode::Space, KeyCode::Space),
            (WinitKeyCode::Enter, KeyCode::Enter),
            (WinitKeyCode::Escape, KeyCode::Escape),
            (WinitKeyCode::ArrowUp, KeyCode::ArrowUp),
            (WinitKeyCode::ArrowDown, KeyCode::ArrowDown),
            (WinitKeyCode::ArrowLeft, KeyCode::ArrowLeft),
            (WinitKeyCode::ArrowRight, KeyCode::ArrowRight),
            (WinitKeyCode::ShiftLeft, KeyCode::Shift),
            (WinitKeyCode::ShiftRight, KeyCode::Shift),
            (WinitKeyCode::ControlLeft, KeyCode::Ctrl),
            (WinitKeyCode::ControlRight, KeyCode::Ctrl),
            (WinitKeyCode::AltLeft, KeyCode::Alt),
            (WinitKeyCode::AltRight, KeyCode::Alt),
            (WinitKeyCode::Tab, KeyCode::Tab),
            (WinitKeyCode::Backspace, KeyCode::Backspace),
            (WinitKeyCode::Digit1, KeyCode::Digit1),
            (WinitKeyCode::Digit2, KeyCode::Digit2),
            (WinitKeyCode::Digit3, KeyCode::Digit3),
        ];
        for (winit_code, abstract_code) in table {
            let key = physical(winit_code);
            assert_eq!(
                map_physical_key(key),
                Some(abstract_code),
                "map {winit_code:?}"
            );
            assert_eq!(
                translate_key(key, ElementState::Pressed),
                Some(InputEvent::KeyPressed(abstract_code)),
                "press {winit_code:?}"
            );
            assert_eq!(
                translate_key(key, ElementState::Released),
                Some(InputEvent::KeyReleased(abstract_code)),
                "release {winit_code:?}"
            );
        }
    }

    #[test]
    fn unmapped_keys_yield_none() {
        // Letters/digits outside the abstract subset, function and
        // numpad keys, OS keys, and unidentified physical keys.
        for code in [
            WinitKeyCode::KeyG,
            WinitKeyCode::KeyQ,
            WinitKeyCode::KeyZ,
            WinitKeyCode::Digit0,
            WinitKeyCode::Digit4,
            WinitKeyCode::F1,
            WinitKeyCode::NumpadEnter,
            WinitKeyCode::Delete,
            WinitKeyCode::SuperLeft,
            WinitKeyCode::CapsLock,
        ] {
            let key = physical(code);
            assert_eq!(map_physical_key(key), None, "unmapped {code:?}");
            assert_eq!(translate_key(key, ElementState::Pressed), None);
            assert_eq!(translate_key(key, ElementState::Released), None);
        }
        let unidentified = PhysicalKey::Unidentified(NativeKeyCode::Unidentified);
        assert_eq!(map_physical_key(unidentified), None);
    }

    fn mouse_event(state: ElementState, button: WinitMouseButton) -> WindowEvent {
        WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button,
        }
    }

    #[test]
    fn mouse_buttons_translate_through_window_event() {
        for (winit_button, abstract_button) in [
            (WinitMouseButton::Left, MouseButton::Left),
            (WinitMouseButton::Right, MouseButton::Right),
            (WinitMouseButton::Middle, MouseButton::Middle),
        ] {
            assert_eq!(
                translate_window_event(&mouse_event(ElementState::Pressed, winit_button)),
                Some(InputEvent::MousePressed(abstract_button))
            );
            assert_eq!(
                translate_window_event(&mouse_event(ElementState::Released, winit_button)),
                Some(InputEvent::MouseReleased(abstract_button))
            );
        }
    }

    #[test]
    fn unmapped_mouse_buttons_yield_none() {
        for button in [
            WinitMouseButton::Back,
            WinitMouseButton::Forward,
            WinitMouseButton::Other(7),
        ] {
            assert_eq!(
                translate_window_event(&mouse_event(ElementState::Pressed, button)),
                None,
                "unmapped {button:?}"
            );
            assert_eq!(
                translate_window_event(&mouse_event(ElementState::Released, button)),
                None,
                "unmapped {button:?}"
            );
        }
    }

    #[test]
    fn focus_loss_translates_and_other_events_do_not() {
        assert_eq!(
            translate_window_event(&WindowEvent::Focused(false)),
            Some(InputEvent::FocusLost)
        );
        assert_eq!(translate_window_event(&WindowEvent::Focused(true)), None);
        assert_eq!(translate_window_event(&WindowEvent::RedrawRequested), None);
        assert_eq!(
            translate_window_event(&WindowEvent::CursorMoved {
                device_id: DeviceId::dummy(),
                position: winit::dpi::PhysicalPosition::new(1.0, 2.0),
            }),
            None
        );
        assert_eq!(
            translate_window_event(&WindowEvent::Resized(
                winit::dpi::PhysicalSize::new(10, 10,)
            )),
            None
        );
    }
}
