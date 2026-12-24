SELECT COUNT(*) FROM badges as b, posts as p WHERE b.UserId = p.OwnerUserId AND p.AnswerCount>=0 AND p.AnswerCount<=1 AND p.CommentCount>=0 AND p.CommentCount<=0;
