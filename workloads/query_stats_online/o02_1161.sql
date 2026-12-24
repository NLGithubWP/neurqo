SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-06-29 09:52:38'::timestamp AND c.Score=0;
