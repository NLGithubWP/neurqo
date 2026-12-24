SELECT COUNT(*) FROM comments as c, badges as b, users as u WHERE c.UserId = u.Id AND b.UserId = u.Id AND c.CreationDate>='2010-10-14 19:18:57'::timestamp AND c.Score=0 AND u.UpVotes>=0;
