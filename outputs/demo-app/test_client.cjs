// Pure application-state tests with a minimal fake DOM. No browser or network.
const assert=require('node:assert/strict');
const fs=require('node:fs');const vm=require('node:vm');const path=require('node:path');
const ids=['runtime','run','notice','saving','saving-label','verdict-title','verdict-copy','problem','answer','budget','examples','live-controls','stop','recorded-tab','live-tab','mode-note','problem-form','download'];
for(const arm of ['base','edited'])for(const part of ['answer','tokens','time','status','output','bar'])ids.push(`${arm}-${part}`);
const elements=Object.fromEntries(ids.map(id=>[id,{id,value:'',className:'',textContent:'',hidden:false,disabled:false,style:{},children:[],lastElementChild:{textContent:''},classList:{toggle(){}},setAttribute(){},append(x){this.children.push(x);}}]));
elements.problem.readOnly=true;elements.budget.value='4096';
const trace=JSON.parse(fs.readFileSync(path.join(__dirname,'../original-replication-20261107-185026/summary.json')));
const rows=fs.readFileSync(path.join(__dirname,'../original-replication-20261107-185026/traces.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
const record={id:'equation',label:'Linear equation',problem:rows[0].problem,answer:'5',max_tokens:4096,results:rows,source:'recorded',recorded:true};
let connection,download;
class Events{constructor(){connection=this;}close(){this.closed=true;}emit(data){this.onmessage({data:JSON.stringify(data)});}}
const context={document:{getElementById:id=>elements[id],createElement:()=>({click(){}})},console,Blob,
 URL:{createObjectURL:b=>{download=b;return 'blob:test';},revokeObjectURL(){}},EventSource:Events,
 setInterval(){},setTimeout(fn){fn();},
 fetch:async(url,options)=>({ok:true,json:async()=>url==='/api/status'?{ready:true}:url==='/api/recorded'?[record]:{id:'test-job'}})};
vm.createContext(context);vm.runInContext(fs.readFileSync(path.join(__dirname,'app.js'),'utf8'),context);
const tick=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
 await tick();await tick();
 assert.equal(elements['base-tokens'].textContent,'1,494');assert.equal(elements['edited-tokens'].textContent,'926');
 assert.equal(elements.saving.textContent,'38%');assert.match(elements.notice.textContent,/Recorded run/);
 elements['live-tab'].onclick();assert.equal(elements['base-tokens'].textContent,'—');
 assert.equal(elements.problem.readOnly,false);assert.equal(elements['live-controls'].hidden,false);
 await elements['problem-form'].onsubmit({preventDefault(){}});assert.equal(elements.run.disabled,true);
 connection.emit({type:'arm_start',arm:'edited'});
 connection.emit({type:'token',arm:'edited',text:'Thinking',tokens:1,seconds:1});
 assert.equal(elements['edited-tokens'].textContent,'1');
 for(const row of rows)connection.emit({type:'arm_done',...row});
 connection.emit({type:'done',status:'complete',results:rows,save_path:'outputs/test-run'});
 assert.equal(elements.run.disabled,false);assert.equal(elements.saving.textContent,'38%');
 elements.download.onclick();const saved=JSON.parse(await download.text());assert.equal(saved.source,'live');assert.equal(saved.results.length,2);
 vm.runInContext("arms={base:{done:true,correct:false,predicted:null,finish_reason:'length',output_tokens:512},edited:{done:true,correct:false,predicted:null,finish_reason:'length',output_tokens:512}};update('base');update('edited');verdict();",context);
 assert.equal(elements['base-status'].textContent,'Token limit reached');assert.equal(elements['verdict-title'].textContent,'Token budget reached');
 console.log('Client state, recorded/live separation, streaming updates and JSON export passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
