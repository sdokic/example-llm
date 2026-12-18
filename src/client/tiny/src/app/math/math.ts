import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  afterRenderEffect,
  inject,
  input,
} from '@angular/core';
import katex from 'katex';

/** Renders a LaTeX expression, updating when its inputs change. */
@Component({
  selector: 'app-math',
  template: '',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host { display: inline-block; max-width: 100%; vertical-align: middle; }
    :host(.math-display) { display: block; overflow-x: auto; }
  `,
  host: { '[class.math-display]': 'display()' },
})
export class MathComponent {
  readonly formula = input.required<string>();
  readonly display = input(false);

  private readonly host = inject(ElementRef<HTMLElement>);

  constructor() {
    afterRenderEffect(() => {
      katex.render(this.formula(), this.host.nativeElement, {
        displayMode: this.display(),
        throwOnError: false,
        // Only \htmlClass is allowed, so a formula can use the theme's color classes.
        trust: (context) => context.command === '\\htmlClass',
        strict: (code: string) => (code === 'htmlExtension' ? 'ignore' : 'warn'),
        output: 'htmlAndMathml',
      });
    });
  }
}
