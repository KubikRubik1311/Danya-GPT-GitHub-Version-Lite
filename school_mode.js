/* Lightweight step-by-step tutoring for Danya GPT Lite. No extra knowledge corpus is loaded. */
(function(root){
  "use strict";
  const yes=new Set(["да","ага","конечно","запускай","включай","давай"]);
  const no=new Set(["нет","не надо","отмена","обычный режим"]);
  function detect(text){
    const q=String(text||"").toLowerCase().replace(/ё/g,"е");
    const math=/\d\s*[+*/=xх-]\s*\d|\b(реши|вычисли|найди значение|уравнение|дроб|процент|задач)/i.test(q);
    const task=["объясни","домашн","упражнен","номер ","параграф","правило","формул","задач","пример"].some(x=>q.includes(x));
    const subject=["математ","алгебр","геометр","истори","русск","физик","хими","биолог","географ","английск"].some(x=>q.includes(x));
    return math||(task&&subject);
  }
  class SchoolTutor{
    constructor(startActive=false){this.pending=false;this.active=Boolean(startActive);this.arithmetic=null;}
    handle(message){
      const q=String(message||"").trim(), low=q.toLowerCase().replace(/ё/g,"е").replace(/[.!?]+$/,"");
      if(this.pending){
        if(yes.has(low)){this.pending=false;this.active=true;return "Школьный режим включён. Я помогу разобраться, а не просто выдам готовое решение. Сначала напиши, что ты уже попробовал, или предложи первый шаг.";}
        if(no.has(low)){this.pending=false;return null;}
        return "Запустить школьный режим? Ответь «да» или «нет».";
      }
      if(this.active){
        if(this.arithmetic){
          const state=this.arithmetic;
          if(low==="подсказка")return state.hint;
          if(!/^\d+$/.test(low))return "Для этого шага напиши только число. Если затрудняешься, напиши «подсказка».";
          const answer=Number(low);
          if(answer!==state.expected)return "Пока не совпало. Проверь вычисление: "+state.hint+" Попробуй ещё раз.";
          if(state.stage==="tens"){state.stage="ones";state.expected=state.ones;state.hint="Теперь сложи единицы: "+(state.a%10)+" + "+(state.b%10)+".";return "Верно! Теперь единицы: сколько будет "+(state.a%10)+" + "+(state.b%10)+"?";}
          if(state.stage==="ones"){state.stage="combine";state.expected=state.tens+state.ones;state.hint="Сложи результаты: "+state.tens+" + "+state.ones+".";return "Отлично! Осталось объединить части. Сколько будет "+state.tens+" + "+state.ones+"?";}
          this.arithmetic=null;return "Правильно! Ты сам получил "+answer+". Почему здесь удобно было разделить числа на десятки и единицы?";
        }
        if(["выключи школьный режим","выйти из школьного режима","обычный режим"].includes(low)){this.active=false;return "Школьный режим выключен. Возвращаемся к обычному общению.";}
        if(["не знаю","не понимаю","помоги","подсказка"].includes(low))return "Подсказка: сначала выдели, что известно и что нужно найти. Какое правило или действие может связать эти данные?";
        if(/похожий пример|аналогичный пример|пример попроще/.test(low))return "Давай на похожем, более простом примере. Сначала определим, какое правило здесь применяется. Попробуй назвать правило, а я проверю.";
        if(/готовый ответ|реши полностью|просто ответ/.test(low))return "Разберём исходное задание вместе, по одному шагу. Напиши, какие данные даны и что требуется найти.";
        const addition=q.match(/(\d+)\s*\+\s*(\d+)/);
        if(addition){const a=Number(addition[1]),b=Number(addition[2]),tens=Math.floor(a/10)*10+Math.floor(b/10)*10,ones=a%10+b%10;this.arithmetic={a,b,tens,ones,stage:"tens",expected:tens,hint:"Сложи десятки отдельно: "+(Math.floor(a/10)*10)+" + "+(Math.floor(b/10)*10)+"."};return "Разберём "+a+" + "+b+" по частям. Сначала сложи десятки отдельно: сколько будет "+(Math.floor(a/10)*10)+" + "+(Math.floor(b/10)*10)+"? Напиши результат.";}
        return "Хорошее начало. Объясни, почему ты выбрал именно этот шаг. Я проверю рассуждение и дам следующую подсказку, если понадобится.";
      }
      if(detect(q)){this.pending=true;return "Похоже, это школьное задание. Запустить школьный режим? В нём я буду помогать шагами, задавать наводящие вопросы и проверять твоё понимание.";}
      return null;
    }
  }
  root.DanyaSchoolTutor=SchoolTutor;
})(typeof window!=="undefined"?window:globalThis);
