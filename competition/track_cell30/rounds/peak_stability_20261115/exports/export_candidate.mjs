import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook} from '@oai/artifact-tool';

const dir=path.dirname(fileURLToPath(import.meta.url));
const payload=JSON.parse(await fs.readFile(path.join(dir,'payload.json'),'utf8'));
if(payload.rows.length!==290||payload.rows.some(r=>r.length!==31))throw Error('Template shape mismatch');
const wb=Workbook.create();const sh=wb.worksheets.add('Forecast');
sh.getRangeByIndexes(0,0,290,31).values=payload.rows;
sh.getRange('A1:F8').format.font={name:'Arial',size:10};
sh.getRange('A1:A8').format.columnWidthPx=185;
sh.getRange('B1:F8').format.columnWidthPx=145;
sh.getRange('B2:F8').setNumberFormat('0.000000');
sh.getRange('A1:F1').format.font.bold=true;
wb.recalculate();
const values=sh.getRangeByIndexes(0,0,290,31).values;
for(let i=0;i<290;i++)for(let j=0;j<31;j++){
  if(values[i][j]!==payload.rows[i][j])throw Error(`Changed value at ${i},${j}`);
  if(i>0&&j>0&&(!Number.isFinite(values[i][j])||values[i][j]<=0))throw Error('Invalid prediction');
}
console.log((await wb.inspect({kind:'region',sheetId:'Forecast',range:'A1:C3',maxChars:1000})).ndjson);
const preview=await wb.render({sheetName:'Forecast',range:'A1:F8',scale:1.5,format:'png'});
await fs.writeFile(path.join(dir,'preview.png'),new Uint8Array(await preview.arrayBuffer()));
// Preserve raw numeric precision and exact template timestamps in the CSV.
const escape=v=>{const s=String(v);return /[",\r\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;};
await fs.writeFile(path.join(dir,payload.filename),values.map(r=>r.map(escape).join(',')).join('\n')+'\n','utf8');
console.log('Exported',payload.filename,'289 rows, 31 columns');
