import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook } from '@oai/artifact-tool';

const dir=path.dirname(fileURLToPath(import.meta.url));
const payload=JSON.parse(await fs.readFile(path.join(dir,'pair_payload.json'),'utf8'));
const escapeCell=v=>{
  const s=String(v);
  return /[",\r\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;
};
for(const item of payload){
  if(item.rows.length!==290 || item.rows.some(r=>r.length!==274)) throw Error('Invalid matrix size');
  const wb=Workbook.create();const sh=wb.worksheets.add('Forecast');
  sh.getRangeByIndexes(0,0,290,274).values=item.rows;
  sh.getRange('A1:E6').format.font={name:'Arial',size:10};
  sh.getRange('A1:A6').format.columnWidthPx=190;
  sh.getRange('B1:E6').format.columnWidthPx=150;
  sh.getRange('B2:E6').setNumberFormat('0.000000');
  sh.getRange('A1:E1').format.font.bold=true;
  wb.recalculate();
  const values=sh.getRangeByIndexes(0,0,290,274).values;
  for(let i=0;i<290;i++)for(let j=0;j<274;j++){
    if(values[i][j]!==item.rows[i][j])throw Error(`Value changed at ${i},${j}`);
    if(i>0&&j>0&&(!Number.isFinite(values[i][j])||values[i][j]<0))throw Error('Invalid prediction');
  }
  const check=await wb.inspect({kind:'table',range:'Forecast!A1:C3',include:'values',tableMaxRows:3,tableMaxCols:3,maxChars:900});
  console.log(item.name,check.ndjson);
  const preview=await wb.render({sheetName:'Forecast',range:'A1:E6',scale:1.5,format:'png'});
  await fs.writeFile(path.join(dir,`${item.name}_preview.png`),new Uint8Array(await preview.arrayBuffer()));
  // CSV has only the required template header, timestamps, and raw numeric values.
  const csv=values.map(r=>r.map(escapeCell).join(',')).join('\n')+'\n';
  await fs.writeFile(path.join(dir,item.filename),csv,'utf8');
  console.log('exported',item.filename,values.length-1,'rows',values[0].length,'columns');
}
