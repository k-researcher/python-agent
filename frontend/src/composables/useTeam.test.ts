import { describe, expect, it } from "vitest";
import { entryLabel, finalAnswerOf, timelineOf, type Entry, type Room } from "./useTeam";

const labels: Record<string, string> = {
  analysis: "Предложение", draft: "Первый вариант", review: "Проверка", revision: "Исправленный вариант",
  recheck: "Повторная проверка", followup: "Продолжение", note: "Уточнение",
};

function entry(seq: number, kind: string, extra: Partial<Entry> = {}): Entry {
  return { seq, at: "", kind, role: "user", text: `текст ${seq}`, ...extra };
}

function room(events: Entry[], status: Room["status"] = "completed"): Room {
  return {
    id: "room", goal: "Задача", status, version: events.at(-1)!.seq + 1, active: false, events,
    profiles: { analyst: "a", critic: "c", lead: "b" }, round: 2, rounds_left: 2, questions_left: 11,
    consent: { team: "team-key", analyst: "a-key", critic: "c-key", lead: "b-key" }, issues: {},
  };
}

const FIRST_ROUND: Entry[] = [
  entry(2, "analysis", { role: "analyst", round: 1 }),
  entry(3, "challenge", { role: "critic", round: 1 }),
  entry(4, "draft", { role: "lead", round: 1 }),
  entry(5, "review", { role: "critic", round: 1, verdict: "accept", responds_to: [4] }),
];

const SECOND_ROUND: Entry[] = [
  entry(6, "followup", { round: 2 }),
  entry(7, "draft", { role: "lead", round: 2 }),
  entry(8, "review", { role: "critic", round: 2, verdict: "accept", responds_to: [4, 6, 7] }),
];

describe("the answer that is shown as verified", () => {
  it("belongs to the last acceptance and to its own round", () => {
    const answer = finalAnswerOf(room([...FIRST_ROUND, ...SECOND_ROUND]));
    expect(answer?.seq).toBe(7);
  });

  it("is not taken from an old approval while a new round runs or is disputed", () => {
    expect(finalAnswerOf(room([...FIRST_ROUND, entry(6, "followup", { round: 2 })], "parallel"))).toBeUndefined();
    const disputed = [...FIRST_ROUND, entry(6, "followup", { round: 2 }),
      entry(7, "draft", { role: "lead", round: 2 }),
      entry(8, "review", { role: "critic", round: 2, verdict: "revise", responds_to: [7] })];
    expect(finalAnswerOf(room(disputed, "blocked"))).toBeUndefined();
  });

  it("is found after questions and answers that followed it", () => {
    const withQuestion = [...FIRST_ROUND, ...SECOND_ROUND,
      entry(9, "question", { round: 2, to: "critic" }),
      entry(10, "answer", { role: "critic", round: 2, responds_to: [9] })];
    expect(finalAnswerOf(room(withQuestion))?.seq).toBe(7);
  });

  it("reads a room that was never continued", () => {
    const single = { ...room(FIRST_ROUND), round: undefined, events: FIRST_ROUND.map((e) => ({ ...e, round: undefined })) };
    expect(finalAnswerOf(single)?.seq).toBe(4);
  });
});

describe("the history of the discussion", () => {
  it("keeps every round, the questions and the answers, without the handoff and the shown answer", () => {
    const events = [...FIRST_ROUND, entry(6, "handoff", { role: "system" }), ...SECOND_ROUND,
      entry(9, "question", { round: 2, to: "lead" }), entry(10, "answer", { role: "lead", round: 2 })];
    expect(timelineOf(room(events)).map((e) => e.seq)).toEqual([2, 3, 4, 5, 6, 8, 9, 10]);
  });

  it("names a question by its addressee and an answer by its author", () => {
    expect(entryLabel(entry(9, "question", { to: "critic" }), labels)).toBe("Вопрос критику");
    expect(entryLabel(entry(10, "answer", { role: "analyst" }), labels)).toBe("Ответ аналитика");
    expect(entryLabel(entry(10, "answer", { role: "lead" }), labels)).toBe("Ответ ведущего");
    expect(entryLabel(entry(6, "followup"), labels)).toBe("Продолжение");
  });
});

describe("свободный диалог", () => {
  it("отделяет итог от реплики ведущего, которую также видел критик", () => {
    const result = room([
      entry(1, "dialogue", { role: "system" }),
      entry(2, "share", { role: "lead", to: "all" }),
      entry(3, "draft", { role: "lead" }),
      entry(4, "review", { role: "critic", verdict: "accept", responds_to: [2, 3] }),
    ]);
    expect(finalAnswerOf(result)).toBeUndefined();
    result.round = 1;
    expect(finalAnswerOf(result)?.seq).toBe(3);
    expect(timelineOf(result).map((e) => e.seq)).toEqual([2, 4]);
  });

  it("связывает ответ с вопросом даже при чередовании сообщений", () => {
    expect(entryLabel(entry(2, "ask", { to: "critic" }), labels)).toBe("Вопрос критику · №2");
    expect(entryLabel(entry(7, "peer_answer", { reply_to: 2 }), labels)).toBe("Ответ на вопрос №2");
    expect(entryLabel(entry(8, "share", { to: "all" }), labels)).toBe("Сообщение всем");
  });
});

describe("итог произвольного состава", () => {
  const author = entry(7, "draft", { role: "m3", round: 2 });
  const check = entry(8, "review", { role: "m5", round: 2, verdict: "accept", responds_to: [7] });
  it("проверка относится к назначенному автору и проверяющему", () => {
    const r = room([author, check]);
    r.lineup = { members: [], writer: "m3", reviewer: "m5" };
    expect(finalAnswerOf(r)).toBe(author);
    r.lineup.reviewer = "m2";
    expect(finalAnswerOf(r)).toBeUndefined();
    r.lineup.reviewer = "m5";
    r.lineup.writer = "m1";
    expect(finalAnswerOf(r)).toBeUndefined();
  });
  it("не переносит итог из другого раунда или из режима без автора", () => {
    const r = room([author], "unverified");
    r.lineup = { members: [], writer: "m3", reviewer: null };
    expect(finalAnswerOf(r)).toBe(author);
    r.round = 3;
    expect(finalAnswerOf(r)).toBeUndefined();
    r.round = 2;
    r.status = "discussed";
    expect(finalAnswerOf(r)).toBeUndefined();
  });
});
