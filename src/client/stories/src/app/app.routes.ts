import { Routes } from '@angular/router';

/**
 * Later cases add their routes here and to the navigation list in the shell. Screens load on first visit, so the
 * first download stays small as the app grows.
 */
export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'write' },
  { path: 'write', loadComponent: () => import('./write/write').then((m) => m.Write), title: 'Write - Tiny stories model' },
  { path: 'tokens', loadComponent: () => import('./tokens/tokens').then((m) => m.Tokens), title: 'Tokens - Tiny stories model' },
  { path: 'next', loadComponent: () => import('./next/next').then((m) => m.Next), title: 'Next token - Tiny stories model' },
  { path: 'training', loadComponent: () => import('./training/training').then((m) => m.Training), title: 'Training - Tiny stories model' },
  { path: 'attention', loadComponent: () => import('./attention/attention').then((m) => m.Attention), title: 'Attention - Tiny stories model' },
  { path: '**', redirectTo: 'write' },
];
