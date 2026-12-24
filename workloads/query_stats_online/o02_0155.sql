SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-27 09:47:45'::timestamp AND c.Score=7;
