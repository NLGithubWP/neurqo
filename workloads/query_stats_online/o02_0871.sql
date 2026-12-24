SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2011-07-20 00:02:13'::timestamp AND c.Score=1;
