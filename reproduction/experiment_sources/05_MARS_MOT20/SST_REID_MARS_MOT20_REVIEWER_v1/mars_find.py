"""File-location diagnostic for MARS. Does not modify the dataset."""
import json, os, sys
from pathlib import Path
from protocol_utils import PROJECT, mars_location_report, savejson

def main():
    report=mars_location_report()
    output=PROJECT/'reviewer_outputs'/'mars'
    output.mkdir(parents=True, exist_ok=True)
    savejson(output/'mars_location_diagnostic.json',report)
    lines=['SST-ReID MARS dataset diagnostic',
           'MARS_ROOT='+os.environ.get('MARS_ROOT','(not set)'),
           '', 'Complete MARS datasets:']
    lines.extend('  '+p for p in report['complete_roots'])
    if not report['complete_roots']:lines.append('  NONE')
    lines+=['','Incomplete info directories:']
    if report['partial_info_directories']:
        for r in report['partial_info_directories']:
            lines.extend(['  '+r['info_dir'], '    Present: '+', '.join(r['found']),
                          '    Missing: '+', '.join(r['missing'])])
    else:lines.append('  NONE FOUND')
    lines+=['','Search roots:']
    for x in report['candidate_roots']:
        lines.append('  '+('EXISTS  ' if x['exists'] else 'MISSING ')+x['path'])
    lines+=['','If complete: run 01_MARS_METADATA_AUDIT.bat.',
            'If incomplete: check that original MARS info metadata is extracted.',
            'MARS_ROOT must be the parent directory of info, not the info directory itself.',
            'No other experiment needs to be rerun. The MOT20 scripts remain independent.',
            '']
    dest=output/'mars_location_diagnostic.txt'
    dest.write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))
    print('DIAGNOSTIC:',dest)
    return 0 if len(report['complete_roots'])==1 else 2
if __name__=='__main__':sys.exit(main())
