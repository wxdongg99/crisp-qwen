from pathlib import Path
import subprocess,tempfile
g=Path(__file__).parent
s=(g/'GALLERY.html').read_text()
old="show(current).catch(e=>el('info').textContent='未能显示图像 · '+e.message)"
new="""(async function test(){
 let errors=[];let timer=setInterval(()=>{},5); const assert=(x,n)=>{if(!x)throw Error(n)};
 for(let i=0;i<rows.length;i++){
   document.title='checking '+i;await show(i);
   for (const v of tabs) {
      if(el(v).hidden) continue;
      el(v).click();
      assert(items.length===10,'count');
      assert(items.every(t=>t.c.toDataURL().length>700),'image');
   }
 }
 await show(4); el('two').click(); el('diff').click(); el('outline').click();
 assert(zoom===2&&change&&edge,'toggle');
 items[1].c.click();assert(el('modal').open,'modal');el('left').click();assert(el('split').value==='512','split');
 el('close').click();el('reset').click();assert(!edge&&!change&&zoom===1,'reset');
 document.title='interactive-success '+rows.length;clearInterval(timer); document.body.innerHTML='<p id="passed">'+rows.length+' cases '+tabs.filter(x=>!el(x).hidden).length+' modes</p>'
})().catch(e=>{document.title='ERROR '+e.message;document.body.innerHTML='<p id="failed">'+e.message+'</p>'})"""
assert old in s
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)/'test.html'
 p.write_text(s.replace(old,new))
 cmd=['/opt/google/chrome/chrome','--user-data-dir='+tmp+'/profile','--headless','--disable-gpu','--disable-background-networking','--no-first-run','--disable-sync','--no-default-browser-check','--virtual-time-budget=8000000','--run-all-compositor-stages-before-draw','--dump-dom',p.as_uri()]
 r=subprocess.run(cmd,capture_output=True,timeout=50,text=True)
 print(r.returncode,r.stdout[:248],r.stdout[-140:])
 assert '<title>interactive-success 32</title>' in r.stdout[:420]
