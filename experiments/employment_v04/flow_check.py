"""Post-hoc denominator check. No parameter, reward or policy changes."""
from economy import csv, HERE
from evaluate import write

def check():
    with (HERE/'inactivity.csv').open() as f:
        out = {r['iso']:r['exit_labour_force_pct_approx'] for r in csv.DictReader(f)}
    rows = []
    with (HERE/'diagnostics.csv').open() as f:
        for row in csv.DictReader(f):
            iso = row['iso']
            if out[iso]=='':
                rows.append([iso]+['']*8)
                continue
            e = float(row['eurostat_job12_approx_pct'])
            n = float(out[iso])
            lo = float(row['job12_min_pct'])
            hi = float(row['job12_max_pct'])
            active = 100*e/(100-n)
            # Stress the approximate bar readings by two points in each direction.
            a_min = 100*(e-2)/(102-n)
            a_max = 100*(e+2)/(98-n)
            rows.append([iso,e,n,active,a_min,a_max,lo-active,hi-active,lo-a_max])
    write('flow_check.csv',['iso','into_job_approx_pct','inactive_approx_pct','active_only_pct',
          'stress_low_pct','stress_high_pct','min_gap_pp','max_gap_pp','min_gap_under_stress_pp'],rows)

if __name__ == '__main__':
    check()
