import { Injectable } from '@angular/core';

@Injectable({ providedIn: 'root' })
export class ClockService {
  nowIso(): string {
    return new Date().toISOString();
  }
}
