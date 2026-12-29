import { useEffect, useRef } from 'react';

/**
 * Move keyboard focus to an answer's heading when it arrives.
 *
 * Without it, a keyboard or screen-reader user who presses Search is told
 * nothing and has to go looking. The page scrolls only as far as needed.
 */
export function useFocusOnArrival<E extends HTMLElement>(arrived: boolean): React.RefObject<E> {
  const container = useRef<E>(null);
  useEffect(() => {
    if (!arrived) return;
    container.current?.querySelector<HTMLElement>('[data-focus-target]')?.focus();
  }, [arrived]);
  return container;
}
