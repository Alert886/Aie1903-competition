import fs from 'node:fs/promises';
import {Workbook} from '@oai/artifact-tool';
const root=process.argv[2];
if(!root)throw new Error('Usage: export_csv.mjs absolute-run-folder');
const payload=JSON.parse(await fs.readFile(`${root}/trial02/csv_values.json`,'utf8'));
if(payload.rows.length!==289||payload.columns.length!==274)throw new Error('Wrong template dimensions');
const col=(n)=>{let out='';while(n){n--;out=String.fromCharCode(65+n%26)+out;n=Math.floor(n/26);}return out;};
const last=col(payload.columns.length);
const workbook=Workbook.create();
const sheet=workbook.worksheets.add('Grid273');
sheet.getRange(`A1:${last}290`).values=[payload.columns,...payload.rows];
sheet.getRange(`A1:${last}1`).format.font={name:'Arial',bold:true,size:10};
sheet.getRange(`A1:${last}1`).format.fill='#E8EDF2';
sheet.getRange('A1:A290').format.columnWidth=23;
sheet.getRange(`B1:${last}290`).format.columnWidth=18;
sheet.getRange(`B2:${last}290`).setNumberFormat('0.0000000000');
workbook.recalculate();
const rows=sheet.getRange(`A1:${last}290`).values;
for(let i=1;i<rows.length;i++){
  if(rows[i][0]!==payload.rows[i-1][0])throw new Error('Timestamp changed');
  for(let j=1;j<274;j++)if(!Number.isFinite(rows[i][j])||rows[i][j]<0||rows[i][j]!==payload.rows[i-1][j])throw new Error('Numeric value changed');
}
console.log((await workbook.inspect({kind:'table',range:'Grid273!A1:D5',include:'values,formulas',tableMaxRows:5,tableMaxCols:4,maxChars:1300})).ndjson);
console.log((await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NUM!',options:{useRegex:true,maxResults:5},maxChars:500})).ndjson);
const preview=await workbook.render({sheetName:'Grid273',range:'A1:D7',scale:1,format:'png'});
await fs.writeFile(`${root}/csv_preview.png`,new Uint8Array(await preview.arrayBuffer()));
const escape=(x)=>{const s=String(x);return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;};
// CSV has no presentation fields: serialize the verified typed worksheet only.
const filename='grid273_GPU_GUARDED_BOUNDED_RESEARCH_20261112.csv';
await fs.writeFile(`${root}/${filename}`,rows.map(r=>r.map(escape).join(',')).join('\r\n')+'\r\n','utf8');
console.log(JSON.stringify({filename,rows:289,columns:274,typedNumericRoundTripExact:true}));
