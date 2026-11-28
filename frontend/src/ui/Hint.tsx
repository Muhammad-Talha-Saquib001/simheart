import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties } from "react";

const GUTTER = 16; // keep the bubble this far from the screen edges
const WIDTH = 280;
const GAP = 6;

/**
 * A small "i" button that shows a help text. It opens on hover (mouse), on keyboard focus
 * and on tap or click, so phones and tablets can read it too, and closes on a second tap,
 * Escape, a tap elsewhere, or scrolling. The bubble is fixed to the screen, so panels that
 * clip their content can't cut it off.
 */
export function Hint({ text, label }: { text: string; label: string }) {
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const [hover, setHover] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [style, setStyle] = useState<CSSProperties>({ visibility: "hidden" });
  const open = hover || pinned;

  useLayoutEffect(() => {
    if (!open || !button.current) return;
    const r = button.current.getBoundingClientRect();
    const width = Math.min(WIDTH, window.innerWidth - 2 * GUTTER);
    const left = Math.min(Math.max(GUTTER, r.left + r.width / 2 - width / 2), window.innerWidth - GUTTER - width);
    const below = r.bottom + GAP;
    const fitsBelow = below + 120 < window.innerHeight;
    setStyle(fitsBelow ? { left, top: below, width } : { left, bottom: window.innerHeight - r.top + GAP, width });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const close = () => {
      setHover(false);
      setPinned(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    const onPointer = (e: PointerEvent) => {
      if (!button.current?.contains(e.target as Node)) close();
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  return (
    <>
      <button
        ref={button}
        type="button"
        className="hint-btn"
        aria-label={`About ${label}`}
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onClick={() => setPinned((p) => !p)}
        onPointerEnter={(e) => e.pointerType === "mouse" && setHover(true)}
        onPointerLeave={(e) => e.pointerType === "mouse" && setHover(false)}
        onFocus={(e) => e.currentTarget.matches(":focus-visible") && setHover(true)}
        onBlur={() => {
          setHover(false);
          setPinned(false);
        }}
      >
        i
      </button>
      {open && (
        <span id={id} role="tooltip" className="hint-pop" style={style}>
          {text}
        </span>
      )}
    </>
  );
}
