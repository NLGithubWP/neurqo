SELECT COUNT(*) FROM badges as b, posts as p WHERE b.UserId = p.OwnerUserId AND b.Date<='2011-01-29 10:27:27'::timestamp AND p.AnswerCount>=2 AND p.AnswerCount<=3;
