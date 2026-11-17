import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook} from '@oai/artifact-tool';

const dir=path.dirname(fileURLToPath(import.meta.url));
const payload=JSON.parse(await fs.readFile(path.join(dir,'payload.json'),'utf8'));
if(payload.columns.length!==31||payload.timestamps.length!==289)throw Error('Invalid Cell30 template');
for(const model of payload.models.filter(m=>!process.argv[2]||m.id===process.argv[2])){
  if(model.values.length!==289||model.values.some(r=>r.length!==30))throw Error('Invalid forecast shape');
  const rows=[payload.columns,...model.values.map((r,i)=>[payload.timestamps[i],...r])];
  const wb=Workbook.create();const sh=wb.worksheets.add('Forecast');
  sh.getRangeByIndexes(0,0,290,31).values=rows;
  sh.getRange('A1:D5').format.font={name:'Arial',size:10};
  sh.getRange('A1:A5').format.columnWidthPx=190;
  sh.getRange('B1:D5').format.columnWidthPx=145;
  sh.getRange('B2:D5').setNumberFormat('0.00');
  sh.getRange('A1:D1').format.font.bold=true;
  wb.recalculate();
  const out=sh.getRangeByIndexes(0,0,290,31).values;
  for(let i=0;i<290;i++)for(let j=0;j<31;j++){
    if(out[i][j]!==rows[i][j])throw Error('Value changed');
    if(i>0&&j>0&&(!Number.isFinite(out[i][j])||out[i][j]<0))throw Error('Invalid forecast');
  }
  console.log(model.id,(await wb.inspect({kind:'region',sheetId:'Forecast',range:'A1:C3',maxChars:700})).ndjson);
  const preview=await wb.render({sheetName:'Forecast',range:'A1:D5',scale:1.5,format:'png'});
  await fs.writeFile(path.join(dir,model.id+'_preview.png'),new Uint8Array(await preview.arrayBuffer()));
  const escape=v=>{const s=String(v);return /[",\r\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;};
  await fs.writeFile(path.join(dir,model.filename),out.map(r=>r.map(escape).join(',')).join('\n')+'\n','utf8');
  console.log('Exported',model.filename);
}
