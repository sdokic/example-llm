import { DOCUMENT } from '@angular/common';
import { Injectable, effect, inject, signal } from '@angular/core';

export type Theme = 'light' | 'dark';

/** Its own key, so this app and the teaching app never change each other's theme. */
export const THEME_KEY = 'stories-theme';

function readStored(): Theme | null {
  try {
    const v = localStorage.getItem(THEME_KEY);
    return v === 'light' || v === 'dark' ? v : null;
  } catch {
    return null;
  }
}

@Injectable({ providedIn: 'root' })
export class ThemeService {
  private readonly doc = inject(DOCUMENT);
  private chosen = readStored();

  readonly theme = signal<Theme>(this.chosen ?? this.systemTheme());

  constructor() {
    effect(() => this.doc.documentElement.setAttribute('data-bs-theme', this.theme()));
  }

  /** Switches the theme and remembers the choice. Until then the system preference decides. */
  toggle(): void {
    const next: Theme = this.theme() === 'dark' ? 'light' : 'dark';
    this.chosen = next;
    this.theme.set(next);
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      // storage unavailable; the theme still applies for this visit
    }
  }

  private systemTheme(): Theme {
    return globalThis.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
}
