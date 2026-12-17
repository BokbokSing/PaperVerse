import { Injectable } from '@angular/core';

@Injectable({ providedIn: 'root' })
export class RuntimeIdService {
  private readonly counters = new Map<string, number>();

  next(scope: string): string {
    const value = (this.counters.get(scope) ?? 0) + 1;
    this.counters.set(scope, value);
    return `${scope}-${value.toString().padStart(3, '0')}`;
  }

  reset(): void {
    this.counters.clear();
  }
}
