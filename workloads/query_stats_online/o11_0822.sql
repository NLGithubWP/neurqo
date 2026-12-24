SELECT COUNT(*) FROM comments as c, badges as b, users as u WHERE u.Id = c.UserId AND c.UserId = b.UserId AND c.CreationDate>='2013-04-05 08:08:22'::timestamp AND c.Score=0 AND u.UpVotes>=0;
