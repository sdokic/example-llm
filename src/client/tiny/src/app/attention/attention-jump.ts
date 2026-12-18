import { Injectable, signal } from '@angular/core';

export type ProjectionTensor =
  | 'block0.attn.concat' | 'block0.attn.out' | 'block0.attn.head0.weights' | 'block0.attn.head1.weights';
export interface ProjectionJump {
  readonly tensor: ProjectionTensor;
  readonly dimension: number;
}

/** Carries navigation from a pipeline value to the existing projection example. */
@Injectable({ providedIn: 'root' })
export class AttentionJump {
  readonly request = signal<ProjectionJump | null>(null);
}
