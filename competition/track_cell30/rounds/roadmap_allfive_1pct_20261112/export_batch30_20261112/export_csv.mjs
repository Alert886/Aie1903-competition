import fs from 'node:fs/promises';
import {Workbook} from '@oai/artifact-tool';
const root="Z:/Allen's document/大二/AIE1903/数据竞赛/track_cell30/rounds/roadmap_allfive_1pct_20261112/export_batch30_20261112";
const workbook=Workbook.create();
if(process.argv.includes('--help-csv')){
  console.log(workbook.help('CSV export',{search:'csv|CSV',include:'index,examples,notes',maxChars:3500}).ndjson);
  process.exit(0);
}
const payload=JSON.parse(await fs.readFile(`${root}/csv_values.json`,'utf8'));
if(payload.rows.length!==289||payload.columns.length!==31)throw new Error('Wrong CSV dimensions');
const sheet=workbook.worksheets.add('Cell30');
sheet.getRange('A1:AE290').values=[payload.columns,...payload.rows];
sheet.getRange('A1:AE1').format.font={name:'Arial',bold:true,size:10};
sheet.getRange('A1:AE1').format.fill='#E8EDF2';
sheet.getRange('A1:A290').format.columnWidth=23;
sheet.getRange('B1:AE290').format.columnWidth=18;
sheet.getRange('B2:AE290').setNumberFormat('0.0000000000');
workbook.recalculate();
const rows=sheet.getRange('A1:AE290').values;
for(let i=1;i<rows.length;i++){
  if(rows[i][0]!==payload.rows[i-1][0])throw new Error('Timestamp changed');
  for(let j=1;j<31;j++)if(!Number.isFinite(rows[i][j])||rows[i][j]<0||rows[i][j]!==payload.rows[i-1][j])throw new Error('Prediction changed in workbook');
}
console.log((await workbook.inspect({kind:'table',range:'Cell30!A1:D5',include:'values,formulas',tableMaxRows:5,tableMaxCols:4,maxChars:1600})).ndjson);
const preview=await workbook.render({sheetName:'Cell30',range:'A1:D7',scale:1,format:'png'});
await fs.writeFile(`${root}/csv_preview.png`,new Uint8Array(await preview.arrayBuffer()));
const escape=(x)=>{const s=String(x);return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;};
const csv=rows.map(r=>r.map(escape).join(',')).join('\r\n')+'\r\n';
const filename='cell30_BATCH30_PROTECTED_WEEKDAY_DEPLOYMENT_UNQUALIFIED_1728_20261112.csv';
await fs.writeFile(`${root}/${filename}`,csv,'utf8');
console.log(JSON.stringify({filename,rows:289,predictionColumns:30,typedNumericRoundTripExact:true}));
