SELECT COUNT(*) FROM comments as c, badges as b, users as u WHERE c.UserId = u.Id AND b.UserId = u.Id AND c.CreationDate>='2012-12-01 22:38:54'::timestamp AND c.Score=1 AND u.UpVotes>=0;
