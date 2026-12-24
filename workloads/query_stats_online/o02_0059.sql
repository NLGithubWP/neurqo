SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-25 17:58:57'::timestamp AND c.Score=5;
