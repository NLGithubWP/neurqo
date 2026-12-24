SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-24 13:56:01'::timestamp AND c.CreationDate>='2014-08-10 23:27:27'::timestamp AND c.Score=1;
