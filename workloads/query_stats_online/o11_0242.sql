SELECT COUNT(*) FROM comments as c, badges as b, users as u WHERE u.Id = c.UserId AND c.UserId = b.UserId AND c.CreationDate>='2014-07-31 21:24:39'::timestamp AND c.Score=0 AND u.UpVotes>=19;
