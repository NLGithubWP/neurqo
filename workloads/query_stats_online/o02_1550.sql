SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-01-03 14:13:20'::timestamp AND c.Score=0;
