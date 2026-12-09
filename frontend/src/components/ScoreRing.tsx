import React from 'react';

interface ScoreRingProps {
  score: number;
  label: string;
  size?: number;
  color?: string;
}

export const ScoreRing: React.FC<ScoreRingProps> = ({
  score,
  label,
  size = 124,
  color,
}) => {
  const clamped = Math.max(0, Math.min(100, score));
  const strokeWidth = 10;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;

  const activeColor =
    color ||
    (clamped >= 78 ? '#10b981' : clamped >= 56 ? '#6366f1' : '#f59e0b');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6 }}>
      <div style={{ position: 'relative', width: size, height: size }}>
        <svg width={size} height={size} style={{ transform: 'rotate(-90deg)' }}>
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="transparent"
            stroke="rgba(148, 163, 184, 0.16)"
            strokeWidth={strokeWidth}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="transparent"
            stroke={activeColor}
            strokeWidth={strokeWidth}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            strokeLinecap="round"
            style={{ transition: 'stroke-dashoffset 0.45s ease' }}
          />
        </svg>
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          <span style={{ fontSize: size * 0.24, fontWeight: 800, letterSpacing: '-0.03em' }}>
            {Math.round(clamped)}
          </span>
          <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>/ 100</span>
        </div>
      </div>
      <span style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
        {label}
      </span>
    </div>
  );
};
